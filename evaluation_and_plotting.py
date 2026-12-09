import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json
import os
import torch
from utils.general_utils import build_rotation
from utils.sh_utils import SH2RGB
from gaussian_renderer import render
try:
    from reflectance.lambert import lambert
    from reflectance.lommel_seeliger import lommel_seeliger
    from reflectance.mcewen import mcewen
    from reflectance.hapke import hapke as hapke_model, HapkeParams
except ImportError:
    from lambert import lambert
    from lommel_seeliger import lommel_seeliger
    from mcewen import mcewen
    from hapke import hapke as hapke_model, HapkeParams
DISK = {'lambert': lambert, 'lommel_seeliger': lommel_seeliger, 'lunar_lambert': mcewen}

def load_sun(source_path):
    with open(os.path.join(source_path, 'sun.json')) as f:
        sun = json.load(f)
    return {k: torch.tensor(v, dtype=torch.float32, device='cuda') for k, v in sun.items()}

def albedo(gaussians):
    return SH2RGB(gaussians._features_dc[:, 0, :]).mean(dim=1)

def gaussian_intensity(view, gaussians, sun_world, model, hapke=None):
    n = build_rotation(gaussians.get_rotation)[:, :, 2]
    to_cam = torch.nn.functional.normalize(view.camera_center[None] - gaussians.get_xyz, dim=1)
    n = torch.where((n * to_cam).sum(1, keepdim=True) < 0, -n, n)
    cos_i = (n @ sun_world).clamp(min=0)
    cos_e = (n * to_cam).sum(1).clamp(min=0)
    phase = torch.rad2deg(torch.acos((to_cam @ sun_world).clamp(-1, 1)))
    a = albedo(gaussians)
    valid = (a > 0) & (cos_i + cos_e > 0.001)
    if model == 'hapke':
        r = hapke_model(a, cos_i, cos_e, phase, hapke)
    else:
        r = DISK[model](a.clamp(min=0), cos_i, cos_e, phase)
    return (torch.where(valid, r, torch.zeros_like(r)), valid)

def render_physics(view, gaussians, pipe, bg, sun_world, scale, bias, model, with_albedo=False, hapke=None):
    c, _ = gaussian_intensity(view, gaussians, sun_world, model, hapke)
    pkg = render(view, gaussians, pipe, bg, override_color=c[:, None].repeat(1, 3))
    pkg['render_raw'] = pkg['render']
    pkg['render'] = scale * pkg['render'] + bias
    if with_albedo:
        a = albedo(gaussians).clamp(min=0)[:, None].repeat(1, 3)
        pkg['rend_albedo'] = render(view, gaussians, pipe, bg, override_color=a)['render']
    return pkg

def eval():
    import os
    import sys
    import json
    import numpy as np
    import torch
    import open3d as o3d
    from argparse import ArgumentParser
    from scipy.spatial import cKDTree
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from arguments import ModelParams, PipelineParams, get_combined_args
    from gaussian_renderer import render, GaussianModel
    from scene import Scene
    from utils.image_utils import psnr
    from utils.loss_utils import ssim
    from utils.point_utils import depths_to_points
    from utils.mesh_utils import to_cam_open3d
    from lpipsPyTorch import lpips
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument('--iteration', default=-1, type=int)
    parser.add_argument('--gt_points', required=True, help='PhoMo points3D.txt with normals and albedo (ground truth)')
    parser.add_argument('--block', default=4, type=int, help='pixel block size for the PhoMo map footprint')
    parser.add_argument('--voxel_size', default=0.04, type=float)
    parser.add_argument('--sdf_trunc', default=0.2, type=float)
    parser.add_argument('--crop_pad', default=0.0, type=float, help='padding (scene units) around the PhoMo region')
    parser.add_argument('--skip_mesh', action='store_true')
    parser.add_argument('--reuse_mesh', action='store_true', help='reuse a saved mesh_phomo_region_<iter>.ply')
    parser.add_argument('--footprint_radius', default=0.2, type=float, help='crop the mesh to within this distance (top-down) of a PhoMo landmark; 0 = box crop only')
    parser.add_argument('--mesh_only', action='store_true', help='only recompute the mesh metrics')
    args = get_combined_args(parser)
    gt = np.loadtxt(args.gt_points, comments='#', usecols=range(8))
    gt_xyz, gt_n, gt_albedo = (gt[:, 1:4], gt[:, 4:7], gt[:, 7])
    gt_n /= np.linalg.norm(gt_n, axis=1, keepdims=True)
    lo, hi = (gt_xyz.min(0) - args.crop_pad, gt_xyz.max(0) + args.crop_pad)
    dataset, pipe = (model.extract(args), pipeline.extract(args))
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    bg = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device='cuda')
    refl_path = os.path.join(dataset.model_path, 'reflectance.json')
    physics = json.load(open(refl_path))['model'] if os.path.exists(refl_path) else None
    if physics:
        sun = load_sun(dataset.source_path)
        corr = torch.load(os.path.join(dataset.model_path, f'image_correction_{scene.loaded_iter}.pt'))
        corr_idx = {n: i for i, n in enumerate(corr['names'])}
        hapke = None
        if physics == 'hapke':
            hapke = HapkeParams()
            hapke.load_state_dict(torch.load(os.path.join(dataset.model_path, f'hapke_params_{scene.loaded_iter}.pt')))
    TEST_MODE = 'mean'

    def do_render(view, with_albedo=False):
        if not physics:
            return render(view, gaussians, pipe, bg)
        if view.image_name in corr_idx:
            s, b = (corr['scale'][corr_idx[view.image_name]], corr['bias'][corr_idx[view.image_name]])
        else:
            s, b = (corr['scale'].mean(), corr['bias'].mean())
        out = render_physics(view, gaussians, pipe, bg, sun[view.image_name], s.cuda(), b.cuda(), physics, with_albedo, hapke=hapke)
        if view.image_name not in corr_idx and TEST_MODE == 'fit':
            raw = out['render_raw'][0].flatten()
            gt_v = view.original_image[0].cuda().flatten()
            A = torch.stack([raw, torch.ones_like(raw)], 1)
            coef = torch.linalg.lstsq(A, gt_v[:, None]).solution[:, 0]
            out['render'] = coef[0] * out['render_raw'] + coef[1]
        return out

    def phomo_maps(view):
        H, W = (view.image_height, view.image_width)
        w2c = view.world_view_transform.T.cpu().numpy()
        pc = gt_xyz @ w2c[:3, :3].T + w2c[:3, 3]
        fx = W / (2 * np.tan(view.FoVx / 2))
        fy = H / (2 * np.tan(view.FoVy / 2))
        u = fx * pc[:, 0] / pc[:, 2] + W / 2
        v = fy * pc[:, 1] / pc[:, 2] + H / 2
        ok = (pc[:, 2] > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx = np.nonzero(ok)[0]
        b = args.block
        cell = (v[idx] // b).astype(int) * (W // b + 1) + (u[idx] // b).astype(int)
        order = np.lexsort((pc[idx, 2], cell))
        first = np.ones(len(order), bool)
        first[1:] = cell[order][1:] != cell[order][:-1]
        near = pc[idx[order], 2]
        zmin = np.repeat(near[first], np.diff(np.append(np.nonzero(first)[0], len(order))))
        keep = idx[order][near <= zmin + 4 * args.voxel_size]
        footprint = np.zeros((H // b + 1, W // b + 1), bool)
        footprint[(v[keep] // b).astype(int), (u[keep] // b).astype(int)] = True
        mask = np.kron(footprint, np.ones((b, b), bool))[:H, :W]
        yy, xx = np.nonzero(mask)
        _, nn = cKDTree(np.stack([u[keep], v[keep]], 1)).query(np.stack([xx + 0.5, yy + 0.5], 1))
        n_map = np.zeros((H, W, 3))
        a_map = np.zeros((H, W))
        n = gt_n[keep][nn]
        cam_dir = pc[keep][nn] @ np.eye(3)
        n_cam = n @ w2c[:3, :3].T
        flip = (n_cam * cam_dir).sum(1) > 0
        n[flip] *= -1
        n_map[yy, xx] = n
        a_map[yy, xx] = gt_albedo[keep][nn]
        return (n_map, a_map, mask)

    def evaluate(views, save_dir=None):
        res = {'psnr': [], 'ssim': [], 'lpips': [], 'normal_err_deg': [], 'albedo_rel_err': []}
        with torch.no_grad():
            for view in views:
                out = do_render(view, with_albedo=physics is not None)
                img = out['render'].clamp(0, 1)[None]
                gt_img = view.original_image.cuda()[None]
                res['psnr'].append(psnr(img, gt_img).mean().item())
                res['ssim'].append(ssim(img, gt_img).item())
                res['lpips'].append(lpips(img, gt_img, net_type='vgg').item())
                n_map, a_map, mask = phomo_maps(view)
                rn = torch.nn.functional.normalize(out['rend_normal'], dim=0).permute(1, 2, 0).cpu().numpy()
                alpha = out['rend_alpha'][0].cpu().numpy()
                m = mask & (alpha > 0.5)
                cos = (rn[m] * n_map[m]).sum(1).clip(-1, 1)
                res['normal_err_deg'].append(float(np.degrees(np.arccos(cos)).mean()))
                if save_dir is not None:
                    os.makedirs(save_dir, exist_ok=True)
                    np.savez_compressed(os.path.join(save_dir, view.image_name + '.npz'), render=img[0, 0].cpu().numpy(), gt=gt_img[0, 0].cpu().numpy(), rend_normal=rn, gt_normal=n_map, mask=m, depth=out['surf_depth'][0].cpu().numpy())
                if 'rend_albedo' in out:
                    ra = out['rend_albedo'][0].cpu().numpy()[m]
                    ga = a_map[m]
                    A = np.stack([ra, np.ones_like(ra)], 1)
                    coef, *_ = np.linalg.lstsq(A, ga, rcond=None)
                    res['albedo_rel_err'].append(float((np.abs(ga - A @ coef) / ga).mean()))
        return ({k: float(np.mean(v)) if v else None for k, v in res.items()}, res)

    def mesh_hausdorff(views):
        mesh_path = os.path.join(dataset.model_path, f'mesh_phomo_region_{scene.loaded_iter}.ply')
        if args.reuse_mesh and os.path.exists(mesh_path):
            return hausdorff_vs_phomo(o3d.io.read_triangle_mesh(mesh_path), mesh_path)
        volume = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=args.voxel_size, sdf_trunc=args.sdf_trunc, color_type=o3d.pipelines.integration.TSDFVolumeColorType.NoColor)
        with torch.no_grad():
            for view, cam in zip(views, to_cam_open3d(views)):
                out = do_render(view)
                depth = out['surf_depth']
                pts = depths_to_points(view, depth).reshape(*depth.shape[1:], 3).cpu().numpy()
                inside = np.all((pts >= lo) & (pts <= hi), axis=-1)
                d = depth[0].cpu().numpy().copy()
                d[~inside | (out['rend_alpha'][0].cpu().numpy() < 0.5)] = 0
                rgb = np.zeros((*d.shape, 3), np.uint8)
                rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(rgb), o3d.geometry.Image(d.astype(np.float32)), depth_scale=1.0, depth_trunc=float(d.max()) + 1.0, convert_rgb_to_intensity=False)
                volume.integrate(rgbd, intrinsic=cam.intrinsic, extrinsic=cam.extrinsic)
        mesh = volume.extract_triangle_mesh()
        box = o3d.geometry.AxisAlignedBoundingBox(lo, hi)
        mesh = mesh.crop(box)
        o3d.io.write_triangle_mesh(mesh_path, mesh)
        return hausdorff_vs_phomo(mesh, mesh_path)

    def hausdorff_vs_phomo(mesh, mesh_path):
        gt_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(gt_xyz))
        src = mesh.sample_points_uniformly(number_of_points=len(gt_xyz) * 2)
        if args.footprint_radius > 0:
            c = gt_xyz.mean(0)
            _, _, vt = np.linalg.svd(gt_xyz - c, full_matrices=False)
            s_loc = (np.asarray(src.points) - c) @ vt[:2].T
            d2, _ = cKDTree((gt_xyz - c) @ vt[:2].T).query(s_loc)
            src = src.select_by_index(np.nonzero(d2 < args.footprint_radius)[0])
        icp = o3d.pipelines.registration.registration_icp(src, gt_pcd, 0.5, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPoint())
        src.transform(icp.transformation)
        s = np.asarray(src.points)
        d_mesh_to_gt, _ = cKDTree(gt_xyz).query(s)
        d_gt_to_mesh, _ = cKDTree(s).query(gt_xyz)
        hausdorff = max(d_mesh_to_gt.max(), d_gt_to_mesh.max())
        size = float(np.linalg.norm(gt_xyz.max(0) - gt_xyz.min(0)))
        both = np.concatenate([d_mesh_to_gt, d_gt_to_mesh])
        return {'d_H': float(hausdorff / size), 'hausdorff_raw': float(hausdorff), 'region_diagonal': size, 'dist_mean': float(both.mean()), 'dist_p95': float(np.percentile(both, 95)), 'dist_p99': float(np.percentile(both, 99)), 'footprint_radius': args.footprint_radius, 'icp_fitness': float(icp.fitness), 'icp_rmse': float(icp.inlier_rmse), 'mesh_vertices': len(mesh.vertices), 'mesh_path': mesh_path}
    if args.mesh_only:
        out_path = os.path.join(dataset.model_path, f'astrosplat_eval_{scene.loaded_iter}.json')
        result = json.load(open(out_path)) if os.path.exists(out_path) else {'iteration': scene.loaded_iter}
        result['mesh'] = mesh_hausdorff(scene.getTrainCameras() + scene.getTestCameras())
        with open(out_path, 'w') as f:
            json.dump(result, f, indent=2)
        print(json.dumps(result['mesh'], indent=2))
        sys.exit(0)
    maps_dir = os.path.join(dataset.model_path, f'eval_maps_{scene.loaded_iter}')
    train_mean, train_all = evaluate(scene.getTrainCameras())
    test_mean, test_all = evaluate(scene.getTestCameras(), save_dir=maps_dir)

    def per_view(views, allres):
        return {v.image_name: {k: allres[k][i] for k in allres if allres[k]} for i, v in enumerate(views)}
    result = {'iteration': scene.loaded_iter, 'reflectance': physics or 'sh', 'train': train_mean, 'test': test_mean, 'test_per_view': per_view(scene.getTestCameras(), test_all), 'train_per_view': per_view(scene.getTrainCameras(), train_all)}
    if physics:
        TEST_MODE = 'fit'
        fit_mean, fit_all = evaluate(scene.getTestCameras())
        result['test_fit'] = fit_mean
        result['test_fit_per_view'] = per_view(scene.getTestCameras(), fit_all)
    if not args.skip_mesh:
        result['mesh'] = mesh_hausdorff(scene.getTrainCameras() + scene.getTestCameras())
    out_path = os.path.join(dataset.model_path, f'astrosplat_eval_{scene.loaded_iter}.json')
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print('saved', out_path)

def plot_models():
    import json
    import os
    import re
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    OUT = 'output\\comparison\\all_models'
    ITERS = [5000, 10000, 15000, 20000, 25000, 30000]
    MODELS = [('SH', 'output\\cornelia_paper_sh', 'D:\\phomo\\train_paper_sh.err', '#7f7f7f'), ('Lambert', 'output\\cornelia_paper_lambert', 'D:\\phomo\\pipeline\\train_lambert_full.err', '#1f77b4'), ('Lommel-Seeliger', 'output\\cornelia_paper_ls', 'D:\\phomo\\pipeline\\train_ls.err', '#ff7f0e'), ('McEwen', 'output\\cornelia_paper_ll', 'D:\\phomo\\pipeline\\train_ll.err', '#2ca02c')]
    PAPER = {'SH': [35.17, 0.9614, 0.128, 7.49, None, 0.0032], 'Lambert': [39.32, 0.9689, 0.1017, 6.3, 0.0474, 0.0015], 'Lommel-Seeliger': [35.68, 0.9608, 0.1189, 6.03, 0.0672, 0.0021], 'McEwen': [38.35, 0.9651, 0.1101, 6.1, 0.0614, 0.0016]}
    METRICS = [('psnr', 'PSNR (dB) ↑'), ('ssim', 'SSIM ↑'), ('lpips', 'LPIPS ↓'), ('normal_err_deg', 'Normal error δθ (°) ↓'), ('albedo_rel_err', 'Albedo error δa ↓')]
    os.makedirs(OUT, exist_ok=True)
    plt.rcParams.update({'figure.dpi': 150, 'axes.grid': True, 'grid.alpha': 0.3, 'font.size': 10})

    def load(d, it):
        p = os.path.join(d, f'astrosplat_eval_{it}.json')
        return json.load(open(p)) if os.path.exists(p) else None

    def test_block(e):
        return e.get('test_fit') or e['test']
    evals = {n: {it: load(d, it) for it in ITERS} for n, d, _, _ in MODELS}
    final = {n: evals[n][30000] for n, *_ in MODELS}
    save = lambda name: (plt.tight_layout(), plt.savefig(os.path.join(OUT, name)), plt.close())
    rows = [['Model', 'PSNR ↑', 'SSIM ↑', 'LPIPS ↓', 'δθ (°) ↓', 'δa ↓', 'd_H ↓']]
    for n, *_ in MODELS:
        p = PAPER[n]
        rows.append([f'Paper {n}', f'{p[0]:.2f}', f'{p[1]:.4f}', f'{p[2]:.4f}', f'{p[3]:.2f}', '–' if p[4] is None else f'{p[4]:.4f}', f'{p[5]:.4f}'])
        t, m = (test_block(final[n]), final[n].get('mesh', {}))
        rows.append([f'Ours {n}', f"{t['psnr']:.2f}", f"{t['ssim']:.4f}", f"{t['lpips']:.4f}", f"{t['normal_err_deg']:.2f}", f"{t['albedo_rel_err']:.4f}" if t.get('albedo_rel_err') is not None else '–', f"{m['d_H']:.4f}" if m else '–'])
    with open(os.path.join(OUT, 'table_canva.tsv'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(('\t'.join(r) for r in rows)) + '\n')
    with open(os.path.join(OUT, 'table_canva.csv'), 'w', encoding='utf-8-sig') as f:
        f.write('\n'.join((','.join(r) for r in rows)) + '\n')
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (k, label) in zip(axes.flat, METRICS):
        for n, _, _, c in MODELS:
            xs = [it for it in ITERS if evals[n][it] and test_block(evals[n][it]).get(k) is not None]
            if xs:
                ax.plot(xs, [test_block(evals[n][it])[k] for it in xs], 'o-', color=c, label=n)
        ax.set_title(label)
        ax.set_xlabel('Iteration')
    axes.flat[0].legend()
    axes.flat[5].axis('off')
    fig.suptitle('Test metrics during training — all models')
    save('01_metrics_vs_iteration.png')
    for i, (k, label) in enumerate(METRICS):
        plt.figure(figsize=(8, 5))
        for n, _, _, c in MODELS:
            xs = [it for it in ITERS if evals[n][it] and test_block(evals[n][it]).get(k) is not None]
            if xs:
                plt.plot(xs, [test_block(evals[n][it])[k] for it in xs], 'o-', color=c, lw=2, label=n)
        plt.title(f'{label} vs iteration (test images)')
        plt.xlabel('Iteration')
        plt.ylabel(label)
        plt.legend()
        save(f'{i + 2:02d}_{k}_vs_iteration.png')
    names = [n for n, *_ in MODELS]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (j, (k, label)) in zip(axes.flat, enumerate(METRICS + [('d_H', 'd_H ↓ (not comparable)')])):
        x = np.arange(len(names))
        paper = [PAPER[n][j] if PAPER[n][j] is not None else np.nan for n in names]
        ours = [(final[n]['mesh']['d_H'] if k == 'd_H' else test_block(final[n]).get(k)) or np.nan for n in names]
        ax.bar(x - 0.2, paper, 0.4, label='Paper', color='#bbbbbb')
        ax.bar(x + 0.2, ours, 0.4, label='Ours', color=[c for *_, c in MODELS])
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15)
        ax.set_title(label)
        if k == 'psnr':
            ax.set_ylim(20, 45)
        if k == 'ssim':
            ax.set_ylim(0.93, 0.98)
    axes.flat[0].legend()
    fig.suptitle('Paper vs ours (iteration 30000, test images)')
    save('07_paper_vs_ours_bars.png')
    for i, (j, (k, label)) in enumerate(enumerate(METRICS)):
        plt.figure(figsize=(8, 5))
        x = np.arange(len(names))
        paper = [PAPER[n][j] if PAPER[n][j] is not None else np.nan for n in names]
        ours = [test_block(final[n]).get(k) or np.nan for n in names]
        b1 = plt.bar(x - 0.2, paper, 0.4, label='Paper', color='#bbbbbb')
        b2 = plt.bar(x + 0.2, ours, 0.4, label='Ours', color=[c for *_, c in MODELS])
        for b in list(b1) + list(b2):
            if not np.isnan(b.get_height()):
                plt.text(b.get_x() + b.get_width() / 2, b.get_height(), f'{b.get_height():.3g}', ha='center', va='bottom', fontsize=8)
        plt.xticks(x, names)
        plt.title(f'{label}: paper vs ours')
        plt.legend()
        if k == 'psnr':
            plt.ylim(20, 45)
        if k == 'ssim':
            plt.ylim(0.93, 0.98)
        save(f'{i + 8:02d}_{k}_paper_vs_ours.png')
    plt.figure(figsize=(10, 5))
    x = np.arange(len(names))
    w = 0.16
    for j, (k, label) in enumerate(METRICS):
        imp = []
        for n in names:
            p, o = (PAPER[n][j], test_block(final[n]).get(k))
            if p is None or o is None:
                imp.append(np.nan)
                continue
            imp.append((o - p) / p * 100 if k in ('psnr', 'ssim') else (p - o) / p * 100)
        plt.bar(x + (j - 2) * w, imp, w, label=label)
    plt.axhline(0, color='k', lw=0.8)
    plt.xticks(x, names)
    plt.ylabel('% better than paper')
    plt.title('How much better than the paper (positive = better)')
    plt.legend(fontsize=8)
    save('13_improvement_over_paper.png')
    pat = re.compile('(\\d+)/30000 \\[.*?Loss=([\\d.]+)')
    plt.figure(figsize=(9, 5))
    for n, _, log, c in MODELS:
        if not os.path.exists(log):
            continue
        pts = {}
        for chunk in open(log, encoding='utf-8', errors='ignore').read().replace('\r', '\n').split('\n'):
            mm = pat.search(chunk)
            if mm:
                pts[int(mm.group(1))] = float(mm.group(2))
        if pts:
            it = np.array(sorted(pts))
            ls = np.array([pts[i] for i in it])
            k = max(1, len(ls) // 200)
            ls = np.convolve(ls, np.ones(k) / k, mode='valid')
            it = it[k // 2:k // 2 + len(ls)]
            plt.plot(it, ls, color=c, label=n)
    plt.yscale('log')
    plt.xlabel('Iteration')
    plt.ylabel('Training loss (smoothed)')
    plt.title('Training loss — all models')
    plt.legend()
    save('14_training_loss.png')
    plt.figure(figsize=(8, 5))
    x = np.arange(len(names))
    plt.bar(x - 0.2, [final[n]['train']['psnr'] for n in names], 0.4, label='Train', color='#9ecae1')
    plt.bar(x + 0.2, [test_block(final[n])['psnr'] for n in names], 0.4, label='Test', color='#3182bd')
    plt.xticks(x, names)
    plt.ylim(20, 48)
    plt.ylabel('PSNR (dB)')
    plt.legend()
    plt.title('Train vs test PSNR (small gap = generalises well)')
    save('15_train_vs_test_psnr.png')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (k, label) in zip(axes, METRICS[:1] + METRICS[3:5]):
        views = sorted(final['McEwen']['test_per_view'])
        x = np.arange(len(views))
        for i, (n, _, _, c) in enumerate(MODELS):
            pv = final[n].get('test_fit_per_view') or final[n]['test_per_view']
            ax.bar(x + (i - 1.5) * 0.2, [pv[v].get(k) or np.nan for v in views], 0.2, color=c, label=n)
        ax.set_xticks(x)
        ax.set_xticklabels([f'Test image {i + 1}' for i in x])
        ax.set_title(label)
    axes[0].legend(fontsize=8)
    fig.suptitle('Per test image')
    save('16_per_test_image.png')
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    x = np.arange(len(names))
    for i, (k, lab) in enumerate([('dist_mean', 'mean'), ('dist_p95', '95th pct'), ('dist_p99', '99th pct')]):
        axes[0].bar(x + (i - 1) * 0.25, [final[n]['mesh'][k] * 1000 for n in names], 0.25, label=lab)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_ylabel('Distance to ground truth (m)')
    axes[0].set_title('Mesh surface error (lower = better)')
    axes[0].legend()
    axes[1].bar(x, [final[n]['mesh']['d_H'] for n in names], color=[c for *_, c in MODELS])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names)
    axes[1].set_title('d_H (normalised Hausdorff) ↓')
    save('17_mesh_accuracy.png')
    view = sorted(final['McEwen']['test_per_view'])[0]
    maps = {n: np.load(os.path.join(d, 'eval_maps_30000', view + '.npz')) for n, d, _, _ in MODELS if os.path.exists(os.path.join(d, 'eval_maps_30000', view + '.npz'))}
    fig, axes = plt.subplots(1, len(maps) + 1, figsize=(4 * (len(maps) + 1), 4.3))
    first = next(iter(maps.values()))
    axes[0].imshow(first['gt'], cmap='gray')
    axes[0].set_title('Ground truth (Dawn image)')
    for ax, (n, m) in zip(axes[1:], maps.items()):
        ax.imshow(m['render'], cmap='gray', vmin=0, vmax=1)
        ax.set_title(f"{n}: {test_block(final[n])['psnr']:.1f} dB")
    for ax in axes:
        ax.axis('off')
    fig.suptitle('Rendered test image — all models', y=1.04)
    save('18_renders_side_by_side.png')
    fig, axes = plt.subplots(1, len(maps), figsize=(4.3 * len(maps), 4.3))
    for ax, (n, m) in zip(np.atleast_1d(axes), maps.items()):
        a, b = (m['rend_normal'], m['gt_normal'])
        a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-08)
        b = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-08)
        err = np.degrees(np.arccos(np.clip(np.abs((a * b).sum(-1)), -1, 1)))
        err[~m['mask'].astype(bool)] = np.nan
        im = ax.imshow(err, cmap='inferno', vmin=0, vmax=20)
        ax.axis('off')
        ax.set_title(f"{n}: δθ {test_block(final[n])['normal_err_deg']:.2f}°")
    fig.colorbar(im, ax=axes, shrink=0.8, label='Normal error (°)')
    fig.suptitle('Where the surface normals are wrong (darker = better)')
    plt.savefig(os.path.join(OUT, '19_normal_error_maps.png'), bbox_inches='tight')
    plt.close()
    plt.figure(figsize=(9, 4.5))
    score_keys = [('psnr', 1), ('ssim', 1), ('lpips', -1), ('normal_err_deg', -1)]
    for i, (n, _, _, c) in enumerate(MODELS):
        vals = []
        for k, s in score_keys:
            allv = np.array([test_block(final[m])[k] for m in names])
            v = test_block(final[n])[k]
            vals.append((v - allv.min()) / (allv.max() - allv.min() + 1e-12) if s > 0 else (allv.max() - v) / (allv.max() - allv.min() + 1e-12))
        plt.bar(np.arange(len(score_keys)) + (i - 1.5) * 0.2, vals, 0.2, color=c, label=n)
    plt.xticks(range(len(score_keys)), ['PSNR', 'SSIM', 'LPIPS', 'Normal error'])
    plt.ylabel('Relative score (1 = best of ours)')
    plt.title('Which model wins each metric')
    plt.legend()
    save('20_model_ranking.png')
    print('wrote', OUT)
    for r in rows:
        print('\t'.join(r))

def plot_comparison():
    import os, sys, glob
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ROOT = os.path.dirname(os.path.abspath(__file__))
    OUT = os.path.join(ROOT, 'docs', 'figures')
    os.makedirs(OUT, exist_ok=True)
    hapke_it = int(sys.argv[1]) if len(sys.argv) > 1 else max((int(p.split('_')[-1]) for p in glob.glob(os.path.join(ROOT, 'output', 'cornelia_paper_hapke', 'eval_maps_*'))))
    MODELS = [('Spherical harmonics\n(no physics)', 'cornelia_paper_sh', 30000), ('Lambert', 'cornelia_paper_lambert', 30000), ('Lommel-Seeliger', 'cornelia_paper_ls', 30000), ('McEwen\n(lunar-Lambert)', 'cornelia_paper_ll', 30000), (f'Hapke\n({hapke_it // 1000}k iterations)', 'cornelia_paper_hapke', hapke_it)]
    VIEWS = ['FC21B0013990_11304061745F1D', 'FC21B0008195_11275021648F1G']

    def crop_box(m, pad=10):
        ys, xs = np.where(m)
        return (slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad))

    def ncolor(n, m):
        img = np.clip((n + 1) / 2, 0, 1)
        img[~m] = 1.0
        return img

    def ang_err(n, gt, m):
        n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-09)
        gt = gt / np.maximum(np.linalg.norm(gt, axis=-1, keepdims=True), 1e-09)
        e = np.degrees(np.arccos(np.clip((n * gt).sum(-1), -1, 1)))
        e[~m] = np.nan
        return e
    for view in VIEWS:
        maps = {}
        for name, folder, it in MODELS:
            p = os.path.join(ROOT, 'output', folder, f'eval_maps_{it}', view + '.npz')
            if os.path.exists(p):
                maps[name] = np.load(p)
        first = next(iter(maps.values()))
        m_all = first['mask'].copy()
        for d in maps.values():
            m_all &= d['mask']
        ys, xs = crop_box(m_all)
        gt_img = first['gt']
        ncol = len(maps) + 1
        fig, ax = plt.subplots(4, ncol, figsize=(3.3 * ncol, 13.6))
        ax[0, 0].imshow(gt_img[ys, xs], cmap='gray', vmin=0, vmax=1)
        ax[0, 0].set_title('Input image (held out)', fontsize=11, weight='bold')
        ax[1, 0].axis('off')
        ax[1, 0].text(0.5, 0.5, 'render error\n|render − image|\n(0 to 0.15)', ha='center', va='center', fontsize=11)
        ax[2, 0].imshow(ncolor(first['gt_normal'], m_all)[ys, xs])
        ax[2, 0].set_title('PhoMo normals (ground truth)', fontsize=11, weight='bold')
        ax[3, 0].axis('off')
        ax[3, 0].text(0.5, 0.5, 'normal angular\nerror δθ\n(0° to 30°)', ha='center', va='center', fontsize=11)
        for j, (name, d) in enumerate(maps.items(), start=1):
            m = m_all
            r, g = (d['render'], d['gt'])
            A = np.stack([r[m], np.ones(m.sum())], 1)
            sc, bi = np.linalg.lstsq(A, g[m], rcond=None)[0]
            r = np.clip(sc * r + bi, 0, 1)
            mse = ((r - g)[m] ** 2).mean()
            psnr = 10 * np.log10(1 / max(mse, 1e-12))
            e = ang_err(d['rend_normal'], d['gt_normal'], m)
            ax[0, j].imshow(r[ys, xs], cmap='gray', vmin=0, vmax=1)
            ax[0, j].set_title(f'{name}\nPSNR {psnr:.1f} dB', fontsize=11)
            im1 = ax[1, j].imshow(np.where(m, np.abs(r - g), np.nan)[ys, xs], cmap='magma', vmin=0, vmax=0.15)
            ax[1, j].set_title(f'mean |error| {np.abs(r - g)[m].mean():.3f}', fontsize=10)
            ax[2, j].imshow(ncolor(d['rend_normal'], m)[ys, xs])
            ax[2, j].set_title('predicted normals', fontsize=10)
            im3 = ax[3, j].imshow(e[ys, xs], cmap='Blues', vmin=0, vmax=30)
            ax[3, j].set_title(f'mean δθ {np.nanmean(e):.2f}°', fontsize=10)
        for a in ax.flat:
            a.set_xticks([])
            a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
        fig.colorbar(im1, ax=ax[1, :].tolist(), shrink=0.8, pad=0.01, label='|render − image|')
        fig.colorbar(im3, ax=ax[3, :].tolist(), shrink=0.8, pad=0.01, label='δθ (deg)')
        fig.suptitle(f'Held-out view {view}: input vs the five reflectance models\n(renders with per-image scale/bias fit, as in the reported metrics; RGB normals = world normal xyz)', fontsize=14, y=1.0)
        out = os.path.join(OUT, f'I_models_{view[:12]}.png')
        fig.savefig(out, dpi=120, bbox_inches='tight')
        plt.close(fig)
        print('saved', out)
COMMANDS = {'eval': eval, 'plot-models': plot_models, 'plot-comparison': plot_comparison}
if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit('usage: python ' + os.path.basename(__file__) + ' {' + '|'.join(COMMANDS) + '} [args]')
    COMMANDS[sys.argv.pop(1)]()
