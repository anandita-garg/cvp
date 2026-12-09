import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json
import os
import torch
from utils.general_utils import build_rotation
from utils.sh_utils import SH2RGB
from gaussian_renderer import render
import numpy as np
import sys
import math
import torch.nn.functional as F
from argparse import ArgumentParser
from tqdm import tqdm
from PIL import Image
from scene import GaussianModel
from scene.cameras import Camera
from scene.colmap_loader import qvec2rotmat
from utils.graphics_utils import focal2fov
from utils.loss_utils import ssim
from utils.image_utils import psnr
from arguments import PipelineParams
import os, sys, json
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr
from plyfile import PlyData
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
MODELS = ('lambert', 'lommel_seeliger', 'lunar_lambert', 'hapke')

def disk_function(model, cos_i, cos_e, phase_deg):
    return DISK[model](1.0, cos_i, cos_e, phase_deg)

def hapke_reflectance(w, cos_i, cos_e, phase_deg, hp):
    return hapke_model(w, cos_i, cos_e, phase_deg, hp)
VIR = 'D:\\phomo\\vir_maps\\DWNVVIR_2\\DATA'
FIT = 'D:\\phomo\\cornelia_color\\spice\\reference_fit.json'
W, H, RES, CLON = (16024, 8012, 44.5, 330.0)
PRODUCTS = {'BI_center': 'VMT_MOSAIC-BI_CENTER_1.IMG', 'BI_depth': 'VMT_MOSAIC-BI_DEPTH_1.IMG', 'BII_center': 'VMT_MOSAIC-BII_CENTER_1.IMG', 'BII_depth': 'VMT_MOSAIC-BII_DEPTH_1.IMG'}

def load_map(key):
    path = os.path.join(VIR, PRODUCTS[key])
    with open(path, 'rb') as f:
        head = f.read(4096).decode('latin1')
    rec = int(head.split('RECORD_BYTES')[1].split('=')[1].split()[0])
    m = np.memmap(path, dtype='>f4', mode='r', offset=rec, shape=(H, W))
    return m

def to_latlon(xyz):
    fit = json.load(open(FIT))
    R, t, s = (np.array(fit['R']), np.array(fit['t']), fit['scale'])
    bf = (np.asarray(xyz) - t) @ R / s
    r = np.linalg.norm(bf, axis=1)
    lat = np.degrees(np.arcsin(bf[:, 2] / r))
    lon = np.degrees(np.arctan2(bf[:, 1], bf[:, 0])) % 360
    return (lat, lon, r)

def latlon_to_pix(lat, lon):
    x = (lon - (CLON - 180)) % 360 * RES
    y = (90 - lat) * RES
    return (x, y)

def sample(m, lat, lon, radius_px=0):
    x, y = latlon_to_pix(lat, lon)
    xi = np.clip(np.round(x).astype(int), 0, W - 1)
    yi = np.clip(np.round(y).astype(int), 0, H - 1)
    v = np.asarray(m[yi, xi], dtype=np.float64)
    v[(v < -1e+30) | ~np.isfinite(v)] = np.nan
    return v

def vir_groundtruth():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from plyfile import PlyData
    from PIL import Image
    ply = PlyData.read('output\\cornelia_paper_ll\\point_cloud\\iteration_30000\\point_cloud.ply')
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], 1)
    lat, lon, r = to_latlon(xyz)
    print(f'Gaussians: lat {np.percentile(lat, 1):.2f}..{np.percentile(lat, 99):.2f}, lon {np.percentile(lon, 1):.2f}..{np.percentile(lon, 99):.2f}, radius {np.median(r):.1f} km')
    print('Cornelia (literature): lat -9.37, lon 15.57 E')
    m = load_map('BI_center')
    x, y = latlon_to_pix(np.array([-9.37]), np.array([15.57]))
    print('Cornelia pixel in VIR map:', x, y)
    cx, cy, h = (int(x[0]), int(y[0]), 450)
    crop = np.array(m[cy - h:cy + h, cx - h:cx + h], dtype=np.float64)
    crop[crop < -1e+30] = np.nan
    print('BI centre in crop: valid', np.isfinite(crop).mean().round(3), 'range', np.nanpercentile(crop, [2, 50, 98]))
    lo, hi = np.nanpercentile(crop, [2, 98])
    g = np.nan_to_num((crop - lo) / (hi - lo), nan=0).clip(0, 1)
    rgb = np.stack([g, g, g], -1)
    gx, gy = latlon_to_pix(lat[::50], lon[::50])
    gx, gy = ((gx - (cx - h)).astype(int), (gy - (cy - h)).astype(int))
    ok = (gx >= 0) & (gx < 2 * h) & (gy >= 0) & (gy < 2 * h)
    rgb[gy[ok], gx[ok], 0] = 1.0
    Image.fromarray((rgb * 255).astype(np.uint8)).save('output\\cornelia_paper_ll\\vir_overlay_check.png')
    print('saved output\\cornelia_paper_ll\\vir_overlay_check.png')
COLOR = 'D:\\phomo\\cornelia_color'
FILTERS = ['F8', 'F2', 'F7', 'F3', 'F6', 'F4', 'F5']
WAVE = {'F2': 555, 'F3': 749, 'F4': 917, 'F5': 965, 'F6': 829, 'F7': 653, 'F8': 438}
TEST_SEQ = 'FC21B00139'
TEST_IDS = set(range(13983, 13990))
F_SUN = {'F2': 1.863, 'F3': 1.274, 'F4': 0.865, 'F5': 0.785, 'F6': 1.058, 'F7': 1.572, 'F8': 1.743}
AU_KM = 149597870.7
PHASE_REF = 40.0

def read_img(path):
    with open(path, 'rb') as f:
        head = f.read(64 * 512).decode('latin1')
    rec = int(head.split('RECORD_BYTES')[1].split('=')[1].split()[0])
    ptr = int(head.split('^IMAGE')[1].split('=')[1].split()[0])
    with open(path, 'rb') as f:
        f.seek((ptr - 1) * rec)
        img = np.frombuffer(f.read(1024 * 1024 * 4), '<f4').reshape(1024, 1024)
    return np.ascontiguousarray(img[::-1]).astype(np.float32)
SEQUENCES = ['FC21B0008195_11275021648F1G', 'FC21B0008203_11275022217F1G', 'FC21B0013975_11304061037F1D', 'FC21B0013990_11304061745F1D', 'FC21B0031559_12205122415F1C', 'FC21B0031574_12205123303F1C']

def load_colour_cameras(min_fraction=0.5, calibrated=True, test_seq='FC21B0013990_11304061745F1D'):
    poses = json.load(open(os.path.join(COLOR, 'spice', 'poses_colour_refcorr.json')))
    sun = json.load(open(os.path.join(COLOR, 'spice', 'sun_colour_refcorr.json')))
    intr = {}
    for line in open(os.path.join(COLOR, 'spice', 'cameras_colour.txt')):
        if line.startswith('#') or not line.strip():
            continue
        e = line.split()
        intr[int(e[0])] = tuple(map(float, e[4:6]))
    names = sorted((n for n, v in poses.items() if v['phomo_patch_fraction_in_frame'] >= min_fraction))
    raw = {n: read_img(os.path.join(COLOR, 'raw', n + '.IMG')) for n in names}
    norm = {}
    if calibrated:
        for n in names:
            lbl = open(os.path.join(COLOR, 'raw', n + '.LBL'), encoding='latin1').read()
            d_au = float(lbl.split('SPACECRAFT_SOLAR_DISTANCE')[1].split('=')[1].split()[0]) / AU_KM
            norm[n] = F_SUN[poses[n]['filter']] / (math.pi * d_au ** 2)
    else:
        for f in FILTERS:
            v = float(np.percentile(np.stack([raw[n] for n in names if poses[n]['filter'] == f]), 99.95))
            norm.update({n: v for n in names if poses[n]['filter'] == f})
    cams = []
    for uid, n in enumerate(names):
        p = poses[n]
        fx, fy = intr[int(p['filter'][1])]
        img = torch.from_numpy(raw[n] / norm[n])[None].repeat(3, 1, 1)
        cam = Camera(colmap_id=uid, R=np.transpose(qvec2rotmat(np.array(p['qvec']))), T=np.array(p['tvec']), FoVx=focal2fov(fx, 1024), FoVy=focal2fov(fy, 1024), image=img, gt_alpha_mask=None, image_name=n, uid=uid)
        cam.filter = p['filter']
        cam.sun = torch.tensor(sun[n], dtype=torch.float32, device='cuda')
        cam.seq = p['corrected_with']
        cam.is_test = cam.seq == test_seq
        cams.append(cam)
    return (cams, norm)

def geometry_terms(view, g):
    n = build_rotation(g.get_rotation)[:, :, 2]
    to_cam = F.normalize(view.camera_center[None] - g.get_xyz, dim=1)
    n = torch.where((n * to_cam).sum(1, keepdim=True) < 0, -n, n)
    cos_i = (n @ view.sun).clamp(min=0)
    cos_e = (n * to_cam).sum(1).clamp(min=0)
    phase = torch.rad2deg(torch.acos((to_cam @ view.sun).clamp(-1, 1)))
    return (cos_i, cos_e, phase)

def intensity(a, terms, model, hapke):
    cos_i, cos_e, phase = terms
    valid = (a > 0) & (cos_i + cos_e > 0.001)
    r = hapke_reflectance(a, cos_i, cos_e, phase, hapke) if model == 'hapke' else a.clamp(min=0) * disk_function(model, cos_i, cos_e, phase)
    return torch.where(valid, r, torch.zeros_like(r))

def shift_image(img, s):
    C, H, W = img.shape
    theta = torch.zeros(1, 2, 3, device=img.device)
    theta[0, 0, 0] = theta[0, 1, 1] = 1
    theta[0, 0, 2] = -2 * s[0] / W
    theta[0, 1, 2] = -2 * s[1] / H
    grid = F.affine_grid(theta, (1, C, H, W), align_corners=False)
    return F.grid_sample(img[None], grid, align_corners=False, padding_mode='zeros')[0]

def integer_shift(render_img, gt, mask, search=12):
    r = (render_img - render_img[mask].mean()) * mask
    best, arg = (-2, (0, 0))
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            rs = torch.roll(r, (dy, dx), (0, 1))
            ms = torch.roll(mask, (dy, dx), (0, 1))
            gv = gt[ms]
            rv = rs[ms]
            gv = gv - gv.mean()
            ncc = (rv * gv).sum() / (rv.norm() * gv.norm() + 1e-09)
            if ncc > best:
                best, arg = (ncc.item(), (dx, dy))
    return (arg, best)

def fit_scale_bias(pred, gt, mask):
    A = torch.stack([pred[mask], torch.ones_like(pred[mask])], 1)
    return torch.linalg.lstsq(A, gt[mask][:, None]).solution[:, 0]

def masked_metrics(pred, gt, mask):
    m = mask.float()[None].repeat(3, 1, 1)
    p, g = ((pred * m).clamp(0, 1), (gt * m).clamp(0, 1))
    mse = (((p - g) ** 2).sum() / m.sum()).item()
    return {'psnr': 10 * math.log10(1 / max(mse, 1e-12)), 'ssim': ssim(p, g).item(), 'l1': ((p - g).abs().sum() / m.sum()).item()}

def train():
    ap = ArgumentParser()
    pp = PipelineParams(ap)
    ap.add_argument('-m', '--model_path', required=True)
    ap.add_argument('--iteration', type=int, default=30000)
    ap.add_argument('--reflectance', choices=MODELS, required=True)
    ap.add_argument('--iterations', type=int, default=3000)
    ap.add_argument('--albedo_lr', type=float, default=0.001, help='lr of the per-band log albedo ratio')
    ap.add_argument('--lambda_ratio', type=float, default=0.005, help='weak L2 penalty pulling band albedo to the clear albedo')
    ap.add_argument('--lambda_smooth', type=float, default=0.5, help='3D voxel smoothness of band deviations')
    ap.add_argument('--voxel', type=float, default=0.2, help='smoothness voxel size (scene units = km)')
    ap.add_argument('--lambda_scale', type=float, default=0.0001, help='prior on per-frame calibration scale (sigma 5%%)')
    ap.add_argument('--no_phase_reddening', dest='phase_reddening', action='store_false', help='pure published model: no ad-hoc phase term (use with --reflectance hapke, where the Hapke phase function and opposition surge describe the phase behaviour; Hapke 1981, Li et al. 2013)')
    ap.add_argument('--alpha_thresh', type=float, default=0.5, help='rendered opacity above which pixels count')
    ap.add_argument('--shift_lr', type=float, default=0.01)
    ap.add_argument('--lambda_dssim', type=float, default=0.2)
    ap.add_argument('--out', default=None)
    ap.add_argument('--test_seq', default='FC21B0013990_11304061745F1D', choices=SEQUENCES, help='held-out colour sequence (clear reference frame name)')
    args = ap.parse_args()
    pipe = pp.extract(args)
    out = args.out or os.path.join(args.model_path, f'multispectral_{args.iteration}')
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)
    g = GaussianModel(0)
    g.load_ply(os.path.join(args.model_path, 'point_cloud', f'iteration_{args.iteration}', 'point_cloud.ply'))
    for t in (g._xyz, g._rotation, g._scaling, g._opacity, g._features_dc, g._features_rest):
        t.requires_grad_(False)
    hapke = HapkeParams() if args.reflectance == 'hapke' else None
    a_clear = albedo(g).detach()
    print(f'{a_clear.shape[0]} Gaussians, clear albedo mean {a_clear.mean():.4f}')
    cams, norm = load_colour_cameras(test_seq=args.test_seq)
    train = [c for c in cams if not c.is_test]
    test = [c for c in cams if c.is_test]
    print(f'{len(train)} train / {len(test)} test colour frames')
    bg = torch.zeros(3, device='cuda')
    terms, mask, shift, sb, sb0 = ({}, {}, {}, {}, {})
    with torch.no_grad():
        for c in tqdm(cams, desc='aligning'):
            terms[c.image_name] = geometry_terms(c, g)
            pk = render(c, g, pipe, bg, override_color=intensity(a_clear, terms[c.image_name], args.reflectance, hapke)[:, None].repeat(1, 3))
            alpha = pk['rend_alpha'][0]
            m = alpha > args.alpha_thresh
            m = -F.max_pool2d(-m.float()[None, None], 5, 1, 2)[0, 0] > 0.5
            m[:16], m[-16:], m[:, :16], m[:, -16:] = (False, False, False, False)
            (dx, dy), ncc = integer_shift(pk['render'][0], c.original_image[0].cuda(), m)
            shift[c.image_name] = torch.tensor([float(dx), float(dy)], device='cuda')
            mask[c.image_name] = torch.roll(m, (dy, dx), (0, 1)) & m
            rs = torch.roll(pk['render'][0], (dy, dx), (0, 1))
            sb[c.image_name] = fit_scale_bias(rs, c.original_image[0].cuda(), mask[c.image_name])
            mm = mask[c.image_name]
            gtv = c.original_image[0].cuda()[mm]
            sb0[c.image_name] = (rs[mm] * gtv).sum() / (rs[mm] ** 2).sum()
            c.ncc0 = ncc
    print('mask coverage (fraction of frame):', round(float(np.mean([mask[c.image_name].float().mean().item() for c in cams])), 3))
    print('integer shifts (px):', {c.image_name[6:12] + c.filter: tuple((int(v) for v in shift[c.image_name].tolist())) for c in cams})
    bidx = {f: i for i, f in enumerate(FILTERS)}
    init_off = torch.zeros(len(FILTERS), device='cuda')
    for f in FILTERS:
        init_off[bidx[f]] = torch.log(torch.stack([sb0[c.image_name] for c in train if c.filter == f]).median().clamp(min=0.0001))
    band_offset = torch.nn.Parameter(init_off)
    dev = torch.nn.Parameter(torch.zeros(a_clear.shape[0], len(FILTERS), device='cuda'))
    log_ratio_k = lambda k: band_offset[k] + dev[:, k]
    band_albedo = lambda: a_clear[:, None] * torch.exp(band_offset[None] + dev)
    beta = torch.nn.Parameter(torch.zeros(len(FILTERS), device='cuda'))
    log_scale = torch.nn.ParameterDict({c.image_name: torch.nn.Parameter(torch.zeros(1, device='cuda')) for c in train})
    shifts = torch.nn.ParameterDict({c.image_name: torch.nn.Parameter(shift[c.image_name].clone()) for c in train})
    biases = {c.image_name: torch.zeros(1, device='cuda') for c in train}
    opt = torch.optim.Adam([{'params': [dev], 'lr': args.albedo_lr}, {'params': [band_offset, beta], 'lr': 0.001}, {'params': list(log_scale.values()), 'lr': 0.001}, {'params': list(shifts.values()), 'lr': args.shift_lr}])
    one = torch.ones(1, device='cuda')
    vox = torch.floor(g.get_xyz.detach() / args.voxel).long()
    vox = vox - vox.min(0).values
    vid = torch.unique(vox[:, 0] * 1000003 + vox[:, 1] * 1009 + vox[:, 2], return_inverse=True)[1]
    nvox = int(vid.max()) + 1
    vcount = torch.zeros(nvox, device='cuda').index_add_(0, vid, torch.ones_like(vid, dtype=torch.float32))
    print(f'smoothness voxels: {nvox} ({a_clear.shape[0] / nvox:.1f} Gaussians each)')

    def smooth_penalty(x):
        vm = torch.zeros(nvox, device='cuda').index_add_(0, vid, x) / vcount
        return ((x - vm[vid]) ** 2).mean()

    def predict(c, a_band, s, coef, k=None):
        if k is not None and args.phase_reddening:
            a_band = a_band * torch.exp(beta[k] * (terms[c.image_name][2] - PHASE_REF) / 10)
        col = intensity(a_band, terms[c.image_name], args.reflectance, hapke)[:, None].repeat(1, 3)
        img = render(c, g, pipe, bg, override_color=col)['render']
        return coef[0] * shift_image(img, s) + coef[1]

    @torch.no_grad()
    def evaluate(cams_, use_band):
        res = {}
        for c in cams_:
            a = band_albedo()[:, bidx[c.filter]] if use_band else a_clear
            s = shifts[c.image_name] if c.image_name in shifts else shift[c.image_name]
            raw = predict(c, a, s, torch.tensor([1.0, 0.0], device='cuda'), bidx[c.filter] if use_band else None)
            m = mask[c.image_name]
            coef = fit_scale_bias(raw[0], c.original_image[0].cuda(), m)
            res[c.image_name] = masked_metrics(coef[0] * raw + coef[1], c.original_image.cuda(), m)
        return res
    base_test = evaluate(test, use_band=False)
    progress = tqdm(range(1, args.iterations + 1), desc='multispectral')
    stack = []
    ema = 0.0
    for it in progress:
        if not stack:
            stack = list(np.random.permutation(len(train)))
        c = train[stack.pop()]
        k = bidx[c.filter]
        pred = predict(c, a_clear * torch.exp(log_ratio_k(k)), shifts[c.image_name], torch.cat([torch.exp(log_scale[c.image_name]), biases[c.image_name]]), k)
        gt = c.original_image.cuda()
        m = mask[c.image_name].float()[None]
        l1 = ((pred - gt).abs() * m).sum() / (3 * m.sum())
        loss = (1 - args.lambda_dssim) * l1 + args.lambda_dssim * (1 - ssim(pred * m, gt * m))
        loss = loss + args.lambda_ratio * (dev[:, k] ** 2).mean() + args.lambda_smooth * smooth_penalty(dev[:, k])
        loss = loss + args.lambda_scale * (log_scale[c.image_name] / 0.05).pow(2).sum()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        ema = 0.4 * loss.item() + 0.6 * ema
        if it % 20 == 0:
            progress.set_postfix(loss=f'{ema:.5f}')
    test_res = evaluate(test, use_band=True)
    train_res = evaluate(train, use_band=True)
    summary = {'model_path': args.model_path, 'iteration': args.iteration, 'reflectance': args.reflectance, 'band_norm': norm, 'per_band': {}}
    for f in FILTERS:
        tm = [test_res[n] for n in test_res if n[-3:-1] == f]
        tb = [base_test[n] for n in base_test if n[-3:-1] == f]
        summary['per_band'][f] = {'wavelength_nm': WAVE[f], 'test_psnr_clear_albedo': float(np.mean([r['psnr'] for r in tb])), 'test_psnr_band_albedo': float(np.mean([r['psnr'] for r in tm])), 'test_ssim_band_albedo': float(np.mean([r['ssim'] for r in tm])), 'train_psnr_band_albedo': float(np.mean([train_res[n]['psnr'] for n in train_res if n[-3:-1] == f]))}
    summary['test_psnr_clear_albedo'] = float(np.mean([r['psnr'] for r in base_test.values()]))
    summary['test_psnr_band_albedo'] = float(np.mean([r['psnr'] for r in test_res.values()]))
    with torch.no_grad():
        ba = band_albedo()
        w = g.get_opacity[:, 0]
        mean_spec = ((ba * w[:, None]).sum(0) / w.sum()).cpu().numpy()
    summary['mean_spectrum_albedo'] = {f: float(mean_spec[bidx[f]]) for f in FILTERS}
    summary['mean_spectrum_rel_749'] = {f: float(mean_spec[bidx[f]] / mean_spec[bidx['F3']]) for f in FILTERS}
    summary['phase_beta_per_10deg'] = {f: float(beta[bidx[f]]) for f in FILTERS}
    summary['frame_scale'] = {n: float(torch.exp(v)) for n, v in log_scale.items()}
    summary['shifts_px'] = {n: [round(v, 2) for v in shifts[n].tolist()] for n in shifts}
    summary['test_per_view'] = test_res
    json.dump(summary, open(os.path.join(out, 'multispectral_eval.json'), 'w'), indent=1)
    torch.save({'filters': FILTERS, 'wavelength_nm': [WAVE[f] for f in FILTERS], 'band_albedo': band_albedo().detach().cpu(), 'clear_albedo': a_clear.cpu(), 'phase_beta_per_10deg': beta.detach().cpu(), 'phase_ref_deg': PHASE_REF}, os.path.join(out, 'band_albedo.pt'))
    ref = next((c for c in test if c.filter == 'F2'))
    m = mask[ref.image_name]
    maps = []
    with torch.no_grad():
        alpha = render(ref, g, pipe, bg, override_color=torch.ones(a_clear.shape[0], 3, device='cuda'))['render'][0].clamp(min=1e-06)
        for i, f in enumerate(FILTERS):
            am = render(ref, g, pipe, bg, override_color=band_albedo()[:, i:i + 1].clamp(min=0).repeat(1, 3))['render'][0] / alpha
            maps.append((am / am[m].mean()).cpu().numpy())
    maps = np.stack(maps)
    mk = m.cpu().numpy()
    np.save(os.path.join(out, 'albedo_maps_rel.npy'), maps)
    np.save(os.path.join(out, 'albedo_maps_mask.npy'), mk)

    def save_gray(x, name, lo=None, hi=None):
        v = x[mk]
        lo = np.percentile(v, 1) if lo is None else lo
        hi = np.percentile(v, 99) if hi is None else hi
        y = np.clip((x - lo) / (hi - lo), 0, 1) * mk
        Image.fromarray((y * 255).astype(np.uint8)).save(os.path.join(out, name))
        return (lo, hi)
    for i, f in enumerate(FILTERS):
        save_gray(maps[i], f'albedo_{f}_{WAVE[f]}nm.png')
    B = {f: maps[i] for i, f in enumerate(FILTERS)}
    rgb = []
    for x in (B['F3'] / B['F8'], B['F3'] / B['F4'], B['F8'] / B['F3']):
        v = x[mk]
        lo, hi = (np.percentile(v, 1), np.percentile(v, 99))
        rgb.append(np.clip((x - lo) / (hi - lo), 0, 1) * mk)
    Image.fromarray((np.stack(rgb, -1) * 255).astype(np.uint8)).save(os.path.join(out, 'false_colour_750-440_750-920_440-750.png'))
    save_gray(B['F3'] / B['F4'], 'ratio_750_920_pyroxene_band.png')
    with torch.no_grad():
        clear_map = (render(ref, g, pipe, bg, override_color=a_clear[:, None].repeat(1, 3))['render'][0] / alpha).cpu().numpy()
    v = clear_map[mk]
    lo, hi = (np.percentile(v, 10), np.percentile(v, 90))
    i749 = FILTERS.index('F3')
    spec = {'wavelength_nm': [WAVE[f] for f in FILTERS], 'note': 'band value / patch mean, normalised to 749 nm'}
    for name, sel in (('dark_10pct', mk & (clear_map <= lo)), ('bright_10pct', mk & (clear_map >= hi))):
        s = np.array([maps[i][sel].mean() for i in range(len(FILTERS))])
        spec[name] = (s / s[i749]).round(4).tolist()
    r = (B['F3'] / B['F4'])[mk]
    spec['ratio_749_917_pixel_std'] = float(r.std())
    spec['ratio_749_917_p5_p95'] = [float(np.percentile(r, 5)), float(np.percentile(r, 95))]
    spec['mask_fraction'] = float(mk.mean())
    json.dump(spec, open(os.path.join(out, 'spectrum.json'), 'w'), indent=1)
    print(json.dumps({k: summary[k] for k in ('test_psnr_clear_albedo', 'test_psnr_band_albedo')}, indent=1))
    for f in FILTERS:
        b = summary['per_band'][f]
        print(f"{f} {WAVE[f]:4d} nm  test PSNR clear-albedo {b['test_psnr_clear_albedo']:.2f} -> band-albedo {b['test_psnr_band_albedo']:.2f}  (train {b['train_psnr_band_albedo']:.2f})")
    print('outputs in', out)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
I = {'749': 3, '917': 5, '965': 6}
LAB = {'eucrite': ((2.75, 0.22), (0.96, 0.02)), 'howardite': ((2.9, 0.22), (0.92, 0.03)), 'diogenite': ((3.39, 0.32), (0.84, 0.03))}
PATCH = (-11.7, -6.2, 12.6, 18.9)

def nan_blur(img, sigma):
    if sigma == 0:
        return img
    w = np.isfinite(img).astype(float)
    a = gaussian_filter(np.nan_to_num(img), sigma) / np.maximum(gaussian_filter(w, sigma), 1e-06)
    a[gaussian_filter(w, sigma) < 0.3] = np.nan
    return a

def corr(a, b, n_perm=1000, seed=0):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = (a[ok], b[ok])
    r = float(np.corrcoef(a, b)[0, 1])
    rng = np.random.default_rng(seed)
    perm = np.array([np.corrcoef(a, rng.permutation(b))[0, 1] for _ in range(n_perm)])
    return {'n_pixels': int(ok.sum()), 'pearson_r': r, 'spearman_rho': float(spearmanr(a, b).correlation), 'p_perm': float((1 + (np.abs(perm) >= abs(r)).sum()) / (n_perm + 1))}

def vir_compare():
    ap = ArgumentParser()
    ap.add_argument('--ms', required=True)
    ap.add_argument('--model', default='output\\cornelia_paper_ll\\point_cloud\\iteration_30000\\point_cloud.ply')
    args = ap.parse_args()
    out = os.path.join(args.ms, 'vir_per_gaussian')
    os.makedirs(out, exist_ok=True)
    v = PlyData.read(args.model)['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float64)
    op = 1 / (1 + np.exp(-np.asarray(v['opacity'], dtype=np.float64)))
    d = torch.load(os.path.join(args.ms, 'band_albedo.pt'))
    R = d.get('band_iof_std', d['band_albedo']).numpy().astype(np.float64)
    lat, lon, _ = to_latlon(xyz)
    good = (lat >= PATCH[0]) & (lat <= PATCH[1]) & (lon >= PATCH[2]) & (lon <= PATCH[3]) & (op > 0.5) & (R[:, I['749']] > 0.02) & np.all(R > 0, 1)
    R, op, lat, lon = (R[good], op[good], lat[good], lon[good])
    BS = R[:, I['965']] / R[:, I['749']]
    BC = (R[:, I['749']] + R[:, I['965']]) / R[:, I['917']]
    BT = R[:, I['917']] / R[:, I['965']]
    ALB = R[:, I['749']]
    print(f'{good.sum()} Gaussians in the colour-observed patch')
    wsum = op.sum()
    bcc = BC - (op * BC).sum() / wsum + 2.9
    btc = BT - (op * BT).sum() / wsum + 0.92
    dist = np.stack([((bcc - bc[0]) / bc[1]) ** 2 + ((btc - bt[0]) / bt[1]) ** 2 for bc, bt in LAB.values()], 1)
    litho = dist.argmin(1)
    litho[ALB < np.percentile(ALB, 10)] = 3
    names = list(LAB) + ['dark material']
    frac = {n: float((op * (litho == j)).sum() / wsum) for j, n in enumerate(names)}
    x, y = latlon_to_pix(lat, lon)
    x0, y0 = (int(x.min()) - 80, int(y.min()) - 80)
    Wc, Hc = (int(x.max()) - x0 + 80, int(y.max()) - y0 + 80)
    xi, yi = ((x - x0).astype(int), (y - y0).astype(int))

    def raster(val):
        acc = np.zeros((Hc, Wc))
        cnt = np.zeros((Hc, Wc))
        np.add.at(acc, (yi, xi), val * op)
        np.add.at(cnt, (yi, xi), op)
        return np.where(cnt > 0, acc / np.maximum(cnt, 1e-09), np.nan)
    M = {'BS': raster(BS), 'BC': raster(BC), 'BT': raster(BT), 'albedo': raster(ALB)}
    V = {}
    for k in ('BI_depth', 'BI_center'):
        m = np.array(load_map(k)[y0:y0 + Hc, x0:x0 + Wc], dtype=np.float64)
        m[(m < -1e+30) | ~np.isfinite(m) | (m <= 0)] = np.nan
        V[k] = m
    mod, ref = (nan_blur(1 - M['BS'], 6), nan_blur(V['BI_depth'], 6))
    best = (-2, 0, 0)
    for dy in range(-60, 61, 2):
        for dx in range(-60, 61, 2):
            a = mod[max(0, dy):Hc + min(0, dy), max(0, dx):Wc + min(0, dx)]
            b = ref[max(0, -dy):Hc + min(0, -dy), max(0, -dx):Wc + min(0, -dx)]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() > 1000:
                c = np.corrcoef(a[ok], b[ok])[0, 1]
                if c > best[0]:
                    best = (c, dx, dy)
    _, dx, dy = best

    def shifted(img):
        o = np.full_like(img, np.nan)
        o[max(0, -dy):Hc + min(0, -dy), max(0, -dx):Wc + min(0, -dx)] = img[max(0, dy):Hc + min(0, dy), max(0, dx):Wc + min(0, dx)]
        return o
    M = {k: shifted(v_) for k, v_ in M.items()}
    print(f'registration shift {np.hypot(dx, dy) * 0.1:.2f} km')
    tests = [('BS', 'BI_depth', 'expect negative'), ('BC', 'BI_depth', 'expect positive'), ('BT', 'BI_center', 'expect positive'), ('albedo', 'BI_depth', 'context')]
    res = {'n_gaussians': int(good.sum()), 'registration_shift_km': float(np.hypot(dx, dy) * 0.1), 'lithology_fraction_per_gaussian': frac, 'by_scale': {}}
    for label, sig in (('native 0.1 km', 0), ('0.3 km', 3), ('0.5 km', 5), ('1 km', 10)):
        res['by_scale'][label] = {f'{a} vs VIR {b} ({e})': corr(nan_blur(M[a], sig), nan_blur(V[b], sig)) for a, b, e in tests}
    json.dump(res, open(os.path.join(out, 'gaussian_vs_vir.json'), 'w'), indent=1)
    print('lithology per Gaussian:', {k: round(v_, 3) for k, v_ in frac.items()})
    for scale, t in res['by_scale'].items():
        print(f'--- {scale}')
        for k, s in t.items():
            print(f"  {k:42s} r = {s['pearson_r']:+.3f}  rho = {s['spearman_rho']:+.3f}  n = {s['n_pixels']}")
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 12))
    for a, (img, t, cm) in zip(ax.flat, [(nan_blur(M['BS'], 5), 'Ours: band strength R965/R749 per Gaussian (0.5 km)', 'magma'), (nan_blur(V['BI_depth'], 5), 'VIR ground truth: band I depth (0.5 km)', 'magma_r'), (nan_blur(M['BT'], 5), 'Ours: band tilt R917/R965 per Gaussian (0.5 km)', 'viridis'), (nan_blur(V['BI_center'], 5), 'VIR ground truth: band I centre, um (0.5 km)', 'viridis')]):
        lo, hi = np.nanpercentile(img, [2, 98])
        im = a.imshow(img, cmap=cm, vmin=lo, vmax=hi)
        a.set_title(t)
        a.axis('off')
        plt.colorbar(im, ax=a, shrink=0.8)
    plt.tight_layout()
    fig.savefig(os.path.join(out, 'gaussian_vs_vir_maps.png'), dpi=110)
    plt.close(fig)
    print('saved', os.path.join(out, 'gaussian_vs_vir_maps.png'))

def train_hapke():
    import os, json, math
    import numpy as np
    import torch
    import torch.nn.functional as F
    from argparse import ArgumentParser
    from tqdm import tqdm
    from scene import GaussianModel
    from arguments import PipelineParams
    from gaussian_renderer import render
    from utils.loss_utils import ssim

    def hapke_iof(w, cos_i, cos_e, phase_deg, hp):
        valid = cos_i + cos_e > 0.001
        r = hapke_reflectance(w, cos_i, cos_e, phase_deg, hp) / 4.0
        return torch.where(valid & (cos_i > 0), r, torch.zeros_like(r))

    def main():
        ap = ArgumentParser()
        pp = PipelineParams(ap)
        ap.add_argument('-m', '--model_path', required=True)
        ap.add_argument('--iteration', type=int, default=30000)
        ap.add_argument('--iterations', type=int, default=3000)
        ap.add_argument('--lr', type=float, default=0.01)
        ap.add_argument('--lambda_dssim', type=float, default=0.2)
        ap.add_argument('--test_seq', default='FC21B0013990_11304061745F1D', choices=SEQUENCES)
        ap.add_argument('--out', required=True)
        args = ap.parse_args()
        pipe = pp.extract(args)
        os.makedirs(args.out, exist_ok=True)
        torch.manual_seed(0)
        g = GaussianModel(0)
        g.load_ply(os.path.join(args.model_path, 'point_cloud', f'iteration_{args.iteration}', 'point_cloud.ply'))
        for t in (g._xyz, g._rotation, g._scaling, g._opacity, g._features_dc, g._features_rest):
            t.requires_grad_(False)
        hp = HapkeParams()
        N = g.get_xyz.shape[0]
        cams, _ = load_colour_cameras(test_seq=args.test_seq)
        train = [c for c in cams if not c.is_test]
        test = [c for c in cams if c.is_test]
        bidx = {f: i for i, f in enumerate(FILTERS)}
        bg = torch.zeros(3, device='cuda')
        print(f'{N} Gaussians; {len(train)} train / {len(test)} test frames')
        w_clear = albedo(g).detach().clamp(0.001, 0.999)
        terms, mask, shift = ({}, {}, {})
        scale0 = {f: [] for f in FILTERS}
        with torch.no_grad():
            for c in tqdm(cams, desc='aligning'):
                terms[c.image_name] = geometry_terms(c, g)
                pk = render(c, g, pipe, bg, override_color=hapke_iof(w_clear, *terms[c.image_name], hp)[:, None].repeat(1, 3))
                m = pk['rend_alpha'][0] > 0.5
                m = -F.max_pool2d(-m.float()[None, None], 5, 1, 2)[0, 0] > 0.5
                m[:16], m[-16:], m[:, :16], m[:, -16:] = (False, False, False, False)
                (dx, dy), _ = integer_shift(pk['render'][0], c.original_image[0].cuda(), m)
                shift[c.image_name] = torch.tensor([float(dx), float(dy)], device='cuda')
                mask[c.image_name] = torch.roll(m, (dy, dx), (0, 1)) & m
                if not c.is_test:
                    rs = torch.roll(pk['render'][0], (dy, dx), (0, 1))[mask[c.image_name]]
                    scale0[c.filter].append(float(c.original_image[0].cuda()[mask[c.image_name]].mean() / rs.mean()))
        w0 = torch.stack([(w_clear * float(np.median(scale0[f]))).clamp(0.01, 0.98) for f in FILTERS], 1)
        w_logit = torch.nn.Parameter(torch.logit(w0))
        shifts = torch.nn.ParameterDict({c.image_name: torch.nn.Parameter(shift[c.image_name].clone()) for c in train})
        opt = torch.optim.Adam([{'params': [w_logit], 'lr': args.lr}, {'params': list(shifts.values()), 'lr': 0.01}])

        def predict(c, w_band, s):
            col = hapke_iof(w_band, *terms[c.image_name], hp)[:, None].repeat(1, 3)
            return shift_image(render(c, g, pipe, bg, override_color=col)['render'], s)

        @torch.no_grad()
        def evaluate(cams_, w_fn):
            res = {}
            for c in cams_:
                s = shifts[c.image_name] if c.image_name in shifts else shift[c.image_name]
                pred = predict(c, w_fn(c), s)
                m = mask[c.image_name]
                raw = masked_metrics(pred, c.original_image.cuda(), m)
                coef = fit_scale_bias(pred[0], c.original_image[0].cuda(), m)
                fit = masked_metrics(coef[0] * pred + coef[1], c.original_image.cuda(), m)
                res[c.image_name] = {'psnr_abs': raw['psnr'], 'psnr_fit': fit['psnr'], 'ssim_fit': fit['ssim'], 'mean_ratio_obs_pred': float(c.original_image[0].cuda()[m].mean() / pred[0][m].mean())}
            return res
        base = evaluate(test, lambda c: w0[:, bidx[c.filter]])
        stack, ema = ([], 0.0)
        for it in (bar := tqdm(range(1, args.iterations + 1), desc='hapke multispectral')):
            if not stack:
                stack = list(np.random.permutation(len(train)))
            c = train[stack.pop()]
            pred = predict(c, torch.sigmoid(w_logit[:, bidx[c.filter]]), shifts[c.image_name])
            gt = c.original_image.cuda()
            m = mask[c.image_name].float()[None]
            loss = (1 - args.lambda_dssim) * ((pred - gt).abs() * m).sum() / (3 * m.sum()) + args.lambda_dssim * (1 - ssim(pred * m, gt * m))
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            ema = 0.4 * loss.item() + 0.6 * ema
            if it % 20 == 0:
                bar.set_postfix(loss=f'{ema:.5f}')
        w = torch.sigmoid(w_logit).detach()
        res_test = evaluate(test, lambda c: w[:, bidx[c.filter]])
        res_train = evaluate(train, lambda c: w[:, bidx[c.filter]])
        ci, ce = (torch.full((N,), math.cos(math.radians(30)), device='cuda'), torch.ones(N, device='cuda'))
        g30 = torch.full((N,), 30.0, device='cuda')
        iof_std = torch.stack([hapke_iof(w[:, k], ci, ce, g30, hp) for k in range(len(FILTERS))], 1)
        op = g.get_opacity[:, 0]
        mean_spec = ((iof_std * op[:, None]).sum(0) / op.sum()).cpu().numpy()
        torch.save({'filters': FILTERS, 'wavelength_nm': [WAVE[f] for f in FILTERS], 'band_albedo': w.cpu(), 'band_iof_std': iof_std.cpu(), 'clear_albedo': w_clear.cpu(), 'model': 'hapke_pure', 'phase_beta_per_10deg': torch.zeros(len(FILTERS)), 'phase_ref_deg': 40.0}, os.path.join(args.out, 'band_albedo.pt'))
        per_band = {}
        for f in FILTERS:
            sel = lambda r: [v for n, v in r.items() if n[-3:-1] == f]
            per_band[f] = {'wavelength_nm': WAVE[f], 'test_psnr_fit_init': float(np.mean([v['psnr_fit'] for v in sel(base)])), 'test_psnr_fit': float(np.mean([v['psnr_fit'] for v in sel(res_test)])), 'test_psnr_abs': float(np.mean([v['psnr_abs'] for v in sel(res_test)])), 'train_psnr_fit': float(np.mean([v['psnr_fit'] for v in sel(res_train)])), 'test_obs_over_pred': float(np.mean([v['mean_ratio_obs_pred'] for v in sel(res_test)]))}
        summary = {'model': 'Hapke (1981) per band, Li et al. 2013 parameters; loss 0.8 L1 + 0.2 D-SSIM', 'test_seq': args.test_seq, 'per_band': per_band, 'test_psnr_fit': float(np.mean([v['psnr_fit'] for v in res_test.values()])), 'test_psnr_fit_init': float(np.mean([v['psnr_fit'] for v in base.values()])), 'train_psnr_fit': float(np.mean([v['psnr_fit'] for v in res_train.values()])), 'w_mean': {f: float((w[:, bidx[f]] * op).sum() / op.sum()) for f in FILTERS}, 'mean_spectrum_iof_std': {f: float(mean_spec[bidx[f]]) for f in FILTERS}, 'mean_spectrum_rel_749': {f: float(mean_spec[bidx[f]] / mean_spec[bidx['F3']]) for f in FILTERS}, 'test_per_view': res_test}
        json.dump(summary, open(os.path.join(args.out, 'multispectral_eval.json'), 'w'), indent=1)
        print(json.dumps({k: summary[k] for k in ('test_psnr_fit_init', 'test_psnr_fit', 'train_psnr_fit', 'w_mean', 'mean_spectrum_rel_749')}, indent=1))
    main()

def compose():
    import os
    import sys
    import json
    import numpy as np
    import torch
    from argparse import ArgumentParser
    from PIL import Image
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from scene import GaussianModel
    from arguments import PipelineParams
    from gaussian_renderer import render
    from utils.sh_utils import RGB2SH
    FILTERS = ['F8', 'F2', 'F7', 'F3', 'F6', 'F4', 'F5']
    WAVE = np.array([438, 555, 653, 749, 829, 917, 965])
    I = {w: i for i, w in enumerate(WAVE)}

    def spectral_params(R):
        cont = R[:, I[749]] + (R[:, I[965]] - R[:, I[749]]) * (917 - 749) / (965 - 749)
        return {'band_depth': 1 - R[:, I[917]] / cont.clamp(min=1e-06), 'band_tilt': R[:, I[917]] / R[:, I[965]].clamp(min=1e-06), 'albedo': R[:, I[749]], 'vis_slope': R[:, I[749]] / R[:, I[438]].clamp(min=1e-06)}

    def nfindr(X, p, iters=3, seed=0):
        rng = np.random.default_rng(seed)
        idx = list(rng.choice(len(X), p, replace=False))

        def vol(ids):
            M = np.vstack([np.ones(p), X[ids].T])
            return abs(np.linalg.det(M))
        best = vol(idx)
        for _ in range(iters):
            for j in range(p):
                others = [idx[k] for k in range(p) if k != j]
                M = np.zeros((len(X), p, p))
                M[:, 0, :] = 1
                for col, o in enumerate(others):
                    M[:, 1:, col] = X[o]
                M[:, 1:, p - 1] = X
                v = np.abs(np.linalg.det(M))
                c = int(np.argmax(v))
                if v[c] > best:
                    best = v[c]
                    idx = others + [c]
        return idx

    def project_simplex(V):
        n, p = V.shape
        U, _ = torch.sort(V, dim=1, descending=True)
        css = U.cumsum(1) - 1
        k = torch.arange(1, p + 1, device=V.device, dtype=V.dtype)
        cond = U - css / k > 0
        rho = cond.float().cumsum(1).argmax(1, keepdim=True)
        theta = css.gather(1, rho) / (rho + 1).to(V.dtype)
        return (V - theta).clamp(min=0)

    def fcls(R, E, iters=500):
        n, p = (R.shape[0], E.shape[0])
        A = torch.full((n, p), 1.0 / p, device=R.device)
        L = torch.linalg.eigvalsh(E @ E.T).max()
        for _ in range(iters):
            grad = (A @ E - R) @ E.T
            A = project_simplex(A - grad / L)
        return (A, ((A @ E - R) ** 2).mean(1).sqrt())

    def main():
        ap = ArgumentParser()
        pp = PipelineParams(ap)
        ap.add_argument('-m', '--model_path', required=True)
        ap.add_argument('--iteration', type=int, default=30000)
        ap.add_argument('--ms', required=True, help='multispectral output dir with band_albedo.pt')
        ap.add_argument('--n_end', type=int, default=3)
        args = ap.parse_args()
        pipe = pp.extract(args)
        out = os.path.join(args.ms, 'composition_3d')
        os.makedirs(out, exist_ok=True)
        g = GaussianModel(0)
        g.load_ply(os.path.join(args.model_path, 'point_cloud', f'iteration_{args.iteration}', 'point_cloud.ply'))
        d = torch.load(os.path.join(args.ms, 'band_albedo.pt'))
        assert d['filters'] == FILTERS
        R = d.get('band_iof_std', d['band_albedo']).cuda().clamp(min=0.0001)
        N = R.shape[0]
        op = g.get_opacity[:, 0].detach()
        P = spectral_params(R)
        good = (op > 0.5) & (R[:, I[749]] > 0.02)
        alb, bs = (P['albedo'], R[:, I[965]] / R[:, I[749]])
        q = lambda x, p: torch.quantile(x[good][torch.randperm(int(good.sum()), device='cuda')[:200000]], p)
        pops = {'dark material': good & (alb <= q(alb, 0.05)), 'pyroxene-rich (fresh HED)': good & (alb > q(alb, 0.25)) & (bs <= q(bs, 0.05)), 'background regolith': good & (alb >= q(alb, 0.4)) & (alb <= q(alb, 0.6)) & (bs >= q(bs, 0.4)) & (bs <= q(bs, 0.6))}
        names = list(pops)
        E = torch.stack([(R[s] * op[s, None]).sum(0) / op[s].sum() for s in pops.values()])
        Ep = spectral_params(E)
        pop_size = {n: int(s.sum()) for n, s in pops.items()}
        A, rmse = fcls(R, E)
        LAB = {'eucrite': ((2.75, 0.22), (0.96, 0.02)), 'howardite': ((2.9, 0.22), (0.92, 0.03)), 'diogenite': ((3.39, 0.32), (0.84, 0.03))}
        BC = (R[:, I[749]] + R[:, I[965]]) / R[:, I[917]]
        BT = R[:, I[917]] / R[:, I[965]]
        wg = op * good
        BCc = BC - (BC * wg).sum() / wg.sum() + 2.9
        BTc = BT - (BT * wg).sum() / wg.sum() + 0.92
        dist = torch.stack([((BCc - bc[0]) / bc[1]) ** 2 + ((BTc - bt[0]) / bt[1]) ** 2 for bc, bt in LAB.values()], 1)
        litho = dist.argmin(1)
        litho[A[:, names.index('dark material')] > 0.5] = 3
        litho_names = list(LAB) + ['dark material (non-HED)']
        litho_pal = torch.tensor([[1.0, 0.85, 0.2], [0.55, 0.75, 0.45], [0.2, 0.45, 1.0], [0.3, 0.18, 0.1]], device='cuda')
        pal = {'dark material': [0.35, 0.22, 0.12], 'pyroxene-rich (fresh HED)': [1.0, 0.85, 0.3], 'background regolith': [0.3, 0.55, 0.95]}
        cols = torch.tensor([pal.get(n, list(np.random.default_rng(j).random(3))) for j, n in enumerate(names)], device='cuda', dtype=torch.float32)
        comp_rgb = (A @ cols).clamp(0, 1)
        with torch.no_grad():
            g._features_dc.data = RGB2SH(comp_rgb)[:, None, :]
            g._features_rest.data.zero_()
        g.save_ply(os.path.join(out, 'composition_gaussians.ply'))
        np.savez_compressed(os.path.join(out, 'per_gaussian_composition.npz'), abundances=A.cpu().numpy(), endmember_names=np.array(names), spectra=R.cpu().numpy(), wavelength_nm=WAVE, unmix_rmse=rmse.cpu().numpy(), lithology=litho.cpu().numpy(), lithology_names=np.array(litho_names), **{k: v.cpu().numpy() for k, v in P.items()})
        cams, _ = load_colour_cameras()
        ref = next((c for c in cams if c.is_test and c.filter == 'F2'))
        bg = torch.zeros(3, device='cuda')
        with torch.no_grad():
            alpha = render(ref, g, pipe, bg, override_color=torch.ones(N, 3, device='cuda'))['render'][0]
            m = (alpha > 0.5).cpu().numpy()
            a = alpha.clamp(min=1e-06)
            img = (render(ref, g, pipe, bg, override_color=comp_rgb)['render'] / a).clamp(0, 1)
            Image.fromarray((img.permute(1, 2, 0).cpu().numpy() * m[..., None] * 255).astype(np.uint8)).save(os.path.join(out, 'composition_rgb.png'))
            li = (render(ref, g, pipe, bg, override_color=litho_pal[litho])['render'] / a).clamp(0, 1)
            Image.fromarray((li.permute(1, 2, 0).cpu().numpy() * m[..., None] * 255).astype(np.uint8)).save(os.path.join(out, 'lithology_map.png'))
            for j, n in enumerate(names):
                x = (render(ref, g, pipe, bg, override_color=A[:, j:j + 1].repeat(1, 3))['render'][0] / a).clamp(0, 1).cpu().numpy()
                Image.fromarray((x * m * 255).astype(np.uint8)).save(os.path.join(out, f'abundance_{j}_{n.split()[0]}.png'))
            for k, v in P.items():
                x = (render(ref, g, pipe, bg, override_color=v[:, None].repeat(1, 3))['render'][0] / a).cpu().numpy()
                lo, hi = np.percentile(x[m], [2, 98])
                y = np.clip((x - lo) / (hi - lo), 0, 1)
                rgb = np.stack([np.clip(2 * y, 0, 1), 1 - np.abs(2 * y - 1), np.clip(2 - 2 * y, 0, 1)], -1)
                Image.fromarray((rgb * m[..., None] * 255).astype(np.uint8)).save(os.path.join(out, f'param_{k}.png'))
        with torch.no_grad():
            g._features_dc.data = RGB2SH(litho_pal[litho])[:, None, :]
        g.save_ply(os.path.join(out, 'lithology_gaussians.ply'))
        w = op / op.sum()
        res = {'n_gaussians': N, 'wavelength_nm': WAVE.tolist(), 'endmembers': [{'name': n, 'spectrum_IoF': E[j].cpu().numpy().round(4).tolist(), 'spectrum_rel_749': (E[j] / E[j, I[749]]).cpu().numpy().round(4).tolist(), **{k: float(v[j]) for k, v in Ep.items()}, 'opacity_weighted_mean_abundance': float((A[:, j] * w).sum()), 'fraction_dominant': float(((A.argmax(1) == j).float() * w).sum())} for j, n in enumerate(names)], 'endmember_population_size': pop_size, 'lithology_fraction_opacity_weighted': {n: float((w * (litho == j)).sum()) for j, n in enumerate(litho_names)}, 'lithology_colours': {n: litho_pal[j].tolist() for j, n in enumerate(litho_names)}, 'unmix_rmse_IoF_median': float(rmse.median()), 'unmix_rmse_rel_median': float((rmse / R.mean(1)).median()), 'param_mean_opacity_weighted': {k: float((v * w).sum()) for k, v in P.items()}, 'param_correlation': {a_: {b: round(float(np.corrcoef(P[a_][good].cpu().numpy(), P[b][good].cpu().numpy())[0, 1]), 3) for b in P} for a_ in P}}
        json.dump(res, open(os.path.join(out, 'composition_summary.json'), 'w'), indent=1)
        print(json.dumps(res, indent=1))
    main()

def validate():
    import os
    import sys
    import json
    import numpy as np
    import torch
    import torch.nn.functional as F
    from argparse import ArgumentParser
    from PIL import Image
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from scene import GaussianModel
    from arguments import PipelineParams
    from gaussian_renderer import render
    from utils.point_utils import depths_to_points
    LAB = {'eucrite': {'BC': (2.75, 0.22), 'BT': (0.96, 0.02), 'BS': (0.62, 0.08)}, 'howardite': {'BC': (2.9, 0.22), 'BT': (0.92, 0.03), 'BS': (0.61, 0.06)}, 'diogenite': {'BC': (3.39, 0.32), 'BT': (0.84, 0.03), 'BS': (0.49, 0.07)}}

    def params(R749, R917, R965):
        return {'BC': (R749 + R965) / R917, 'BT': R917 / R965, 'BS': R965 / R749, 'albedo': R749}

    def block(x, m, b=8):
        H, W = x.shape
        x = x[:H // b * b, :W // b * b].reshape(H // b, b, W // b, b)
        m = m[:H // b * b, :W // b * b].reshape(H // b, b, W // b, b)
        cnt = m.sum((1, 3))
        v = (x * m).sum((1, 3)) / np.maximum(cnt, 1)
        return v[cnt == b * b]

    def bootstrap_r(o, m, n_boot=1000, n_perm=1000, seed=0):
        rng = np.random.default_rng(seed)
        r0 = np.corrcoef(o, m)[0, 1]
        n = len(o)
        rs = [np.corrcoef(o[i], m[i])[0, 1] for i in (rng.integers(0, n, n) for _ in range(n_boot))]
        perm = np.array([np.corrcoef(o, rng.permutation(m))[0, 1] for _ in range(n_perm)])
        p = (1 + (perm >= r0).sum()) / (n_perm + 1)
        return (float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5)), float(p))

    def main():
        ap = ArgumentParser()
        pp = PipelineParams(ap)
        ap.add_argument('-m', '--model_path', required=True)
        ap.add_argument('--iteration', type=int, default=30000)
        ap.add_argument('--ms', required=True)
        ap.add_argument('--reflectance', default='lunar_lambert')
        ap.add_argument('--test_seq', default='FC21B0013990_11304061745F1D')
        args = ap.parse_args()
        pipe = pp.extract(args)
        out = os.path.join(args.ms, 'validation')
        os.makedirs(out, exist_ok=True)
        hapke = HapkeParams() if args.reflectance == 'hapke' else None
        g = GaussianModel(0)
        g.load_ply(os.path.join(args.model_path, 'point_cloud', f'iteration_{args.iteration}', 'point_cloud.ply'))
        d = torch.load(os.path.join(args.ms, 'band_albedo.pt'))
        BA = d['band_albedo'].cuda()
        beta = d.get('phase_beta_per_10deg', torch.zeros(len(FILTERS))).cuda()
        phase_ref = d.get('phase_ref_deg', 40.0)
        N = BA.shape[0]
        w_op = g.get_opacity[:, 0].detach()
        mean_spec = (BA * w_op[:, None]).sum(0) / w_op.sum()
        a_clear = d['clear_albedo'].cuda()
        BA_base = a_clear[:, None] / (a_clear * w_op).sum() * w_op.sum() * mean_spec[None]
        cams, _ = load_colour_cameras(test_seq=args.test_seq)
        test = {c.filter: c for c in cams if c.is_test}
        bg = torch.zeros(3, device='cuda')
        ref = test['F3']
        with torch.no_grad():
            pk = render(ref, g, pipe, bg, override_color=torch.ones(N, 3, device='cuda'))
            alpha = pk['rend_alpha'][0]
            depth = pk['surf_depth']
            pts = depths_to_points(ref, depth)
            mask = alpha > 0.5
            H, W = alpha.shape
            obs, pred, pred_b = ({}, {}, {})
            for f, c in test.items():
                k = FILTERS.index(f)
                terms = geometry_terms(c, g)
                ims = []
                red = torch.exp(beta[k] * (terms[2] - phase_ref) / 10)
                for spec in (BA, BA_base):
                    col = intensity(spec[:, k] * red, terms, args.reflectance, hapke)[:, None].repeat(1, 3)
                    ims.append(render(c, g, pipe, bg, override_color=col)['render'][0])
                m_c = render(c, g, pipe, bg, override_color=torch.ones(N, 3, device='cuda'))['rend_alpha'][0] > 0.5
                (dx, dy), _ = integer_shift(ims[0], c.original_image[0].cuda(), m_c)
                ph = torch.cat([pts, torch.ones_like(pts[:, :1])], 1) @ c.full_proj_transform
                ndc = ph[:, :2] / ph[:, 3:4]
                px = (ndc[:, 0] + 1) * W / 2
                py = (ndc[:, 1] + 1) * H / 2

                def sample(img, sx=0, sy=0):
                    gx = (2 * (px + sx) + 1) / W - 1
                    gy = (2 * (py + sy) + 1) / H - 1
                    grid = torch.stack([gx, gy], -1).reshape(1, H, W, 2)
                    return F.grid_sample(img[None, None], grid, align_corners=False)[0, 0]
                obs[f] = sample(c.original_image[0].cuda(), dx, dy)
                pred[f] = sample(ims[0])
                pred_b[f] = sample(ims[1])
                inside = (px > 20) & (px < W - 20) & (py > 20) & (py < H - 20)
                mask &= inside.reshape(H, W)
        mk = mask.cpu().numpy()
        to = lambda dct: {f: v.cpu().numpy() for f, v in dct.items()}
        obs, pred, pred_b = (to(obs), to(pred), to(pred_b))
        Po = params(obs['F3'], obs['F4'], obs['F5'])
        Pm = params(pred['F3'], pred['F4'], pred['F5'])
        Pb = params(pred_b['F3'], pred_b['F4'], pred_b['F5'])
        v1 = {}
        for key, bs in (('BC', 8), ('BT', 8), ('BS', 8), ('albedo', 8), ('BC', 32), ('BT', 32), ('BS', 32)):
            o, m_, b_ = (block(Po[key], mk, bs), block(Pm[key], mk, bs), block(Pb[key], mk, bs))
            key = key if bs == 8 else f'{key}_32px_blocks'
            lo95, hi95, p_perm = bootstrap_r(o, m_)
            v1[key] = {'observed_mean': float(o.mean()), 'model_mean': float(m_.mean()), 'r_model': float(np.corrcoef(o, m_)[0, 1]), 'r_model_ci95': [lo95, hi95], 'p_value_permutation': p_perm, 'r_baseline_no_composition': float(np.corrcoef(o, b_)[0, 1]) if b_.std() > 1e-09 else 0.0, 'rmse_model': float(np.sqrt(((o - m_) ** 2).mean())), 'rmse_baseline': float(np.sqrt(((o - b_) ** 2).mean())), 'n_blocks': int(len(o))}
        sp_o = np.stack([block(obs[f] / np.maximum(obs['F3'], 1e-06), mk) for f in FILTERS], 1)
        sp_m = np.stack([block(pred[f] / np.maximum(pred['F3'], 1e-06), mk) for f in FILTERS], 1)
        v1['spectrum_rel_749'] = {'wavelength_nm': [WAVE[f] for f in FILTERS], 'observed_mean': sp_o.mean(0).round(4).tolist(), 'model_mean': sp_m.mean(0).round(4).tolist(), 'r_per_band': [round(float(np.corrcoef(sp_o[:, i], sp_m[:, i])[0, 1]), 3) if i != FILTERS.index('F3') else None for i in range(len(FILTERS))]}
        for key in ('BT', 'BC', 'albedo'):
            tiles = []
            for P in (Po, Pm, Pb):
                lo, hi = np.percentile(P[key][mk], [2, 98])
                tiles.append(np.clip((P[key] - lo) / max(hi - lo, 1e-09), 0, 1) * mk)
            Image.fromarray((np.concatenate(tiles, 1) * 255).astype(np.uint8)).save(os.path.join(out, f'V1_{key}_observed_model_baseline.png'))
        i = {f: FILTERS.index(f) for f in FILTERS}
        RS = d['band_iof_std'].cuda() if 'band_iof_std' in d else BA
        Pg = params(RS[:, i['F3']], RS[:, i['F4']], RS[:, i['F5']])
        good = (w_op > 0.5) & (BA[:, i['F3']] > 0.02)

        def classify(BC, BT):
            dist = torch.stack([((BC - LAB[t]['BC'][0]) / LAB[t]['BC'][1]) ** 2 + ((BT - LAB[t]['BT'][0]) / LAB[t]['BT'][1]) ** 2 for t in LAB], 1)
            return dist.argmin(1)
        cls = classify(Pg['BC'][good], Pg['BT'][good])
        ww = w_op[good] / w_op[good].sum()
        mean_par = {k: float((v[good] * ww).sum()) for k, v in Pg.items()}
        v2 = {'lab_reference': LAB, 'patch_mean_params': mean_par, 'patch_mean_zscore_vs_howardite': {k: (mean_par[k] - LAB['howardite'][k][0]) / LAB['howardite'][k][1] for k in ('BC', 'BT', 'BS')}, 'class_fraction_raw': {t: float((ww * (cls == j)).sum()) for j, t in enumerate(LAB)}}
        BCc = Pg['BC'][good] - mean_par['BC'] + LAB['howardite']['BC'][0]
        BTc = Pg['BT'][good] - mean_par['BT'] + LAB['howardite']['BT'][0]
        cls_c = classify(BCc, BTc)
        v2['class_fraction_offset_corrected'] = {t: float((ww * (cls_c == j)).sum()) for j, t in enumerate(LAB)}
        bc_g, bt_g = (Pg['BC'][good].cpu().numpy(), Pg['BT'][good].cpu().numpy())
        wg_np = ww.cpu().numpy()

        def wslope(x, y, w):
            mx, my = ((w * x).sum(), (w * y).sum())
            return float((w * (x - mx) * (y - my)).sum() / (w * (x - mx) ** 2).sum())
        bo, to_ = (block(Po['BC'], mk, 8), block(Po['BT'], mk, 8))
        v2['trend_test_BC_vs_BT'] = {'lab_HED_slope_dBT_dBC': -0.19, 'model_gaussians_r': float(np.corrcoef(bc_g, bt_g)[0, 1]), 'model_gaussians_slope': wslope(bc_g, bt_g, wg_np), 'heldout_observed_r': float(np.corrcoef(bo, to_)[0, 1]), 'heldout_observed_slope': wslope(bo, to_, np.ones_like(bo) / len(bo)), 'pass': bool(np.corrcoef(bc_g, bt_g)[0, 1] < 0 and np.corrcoef(bo, to_)[0, 1] < 0)}
        v2['note'] = "offset-corrected = patch mean shifted onto howardite, per Thangjam 2013's finding for the Vesta average"
        v3 = {}
        comp = os.path.join(args.ms, 'composition_3d', 'composition_summary.json')
        if os.path.exists(comp):
            cs = json.load(open(comp))
            for e in cs['endmembers']:
                s = np.array(e['spectrum_IoF'])
                p = params(s[i['F3']], s[i['F4']], s[i['F5']])
                v3[e['name']] = {'albedo_749': float(s[i['F3']]), 'BS (higher = weaker band)': float(p['BS']), 'BC': float(p['BC']), 'BT': float(p['BT']), 'area_fraction_dominant': e['fraction_dominant']}
            names = list(v3)
            dark = [n for n in names if n.startswith('dark')]
            bright = [n for n in names if n.startswith('pyroxene')]
            if dark and bright:
                v3['check_dark_is_darker_and_weaker_band'] = bool(v3[dark[0]]['albedo_749'] < v3[bright[0]]['albedo_749'] and v3[dark[0]]['BS (higher = weaker band)'] > v3[bright[0]]['BS (higher = weaker band)'])
        res = {'V1_heldout_observations': v1, 'V2_lab_HED_meteorites': v2, 'V3_literature_endmembers': v3}
        json.dump(res, open(os.path.join(out, 'validation.json'), 'w'), indent=1)
        print(json.dumps(res, indent=1))
    main()

def plot_crater():
    import os, sys
    import numpy as np, torch
    from argparse import ArgumentParser
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from plyfile import PlyData
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch
    WL = np.array([438, 555, 653, 749, 829, 917, 965])
    ap = ArgumentParser()
    ap.add_argument('--ms', required=True)
    ap.add_argument('--model', default='output\\cornelia_paper_ll\\point_cloud\\iteration_30000\\point_cloud.ply')
    ap.add_argument('--map_only', action='store_true')
    a = ap.parse_args()
    v = PlyData.read(a.model)['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float64)
    op = 1 / (1 + np.exp(-np.asarray(v['opacity'], dtype=np.float64)))
    R = torch.load(os.path.join(a.ms, 'band_albedo.pt'))
    R = R.get('band_iof_std', R['band_albedo']).numpy().astype(np.float64)
    lat, lon, _ = to_latlon(xyz)
    g = (lat >= PATCH[0]) & (lat <= PATCH[1]) & (lon >= PATCH[2]) & (lon <= PATCH[3]) & (op > 0.5) & (R[:, 3] > 0.02) & np.all(R > 0, 1)
    sc = np.exp(np.stack([v['scale_0'], v['scale_1']], 1).astype(np.float64)).max(1)
    R, lat, lon, sc, opg = (R[g], lat[g], lon[g], sc[g], op[g])
    alb = R[:, 3]
    depth = 1 - R[:, 6] / R[:, 3]
    lo, hi = np.percentile(depth, [2, 98])
    dn = np.clip((depth - lo) / (hi - lo), 0, 1)
    cmap = plt.cm.turbo
    shade = np.clip(alb / np.percentile(alb, 98), 0.25, 1)[:, None]
    col = cmap(dn)[:, :3] * shade
    fig = plt.figure(figsize=(18, 11), facecolor='white')
    ax = fig.add_axes([0.25, 0.14, 0.5, 0.78])
    from scipy.ndimage import gaussian_filter
    res = 0.01
    lon0, lat1 = (lon.min(), lat.max())
    W, H = (int((lon.max() - lon0) / res) + 1, int((lat1 - lat.min()) / res) + 1)
    xi, yi = (((lon - lon0) / res).astype(int), ((lat1 - lat) / res).astype(int))
    sig_px = np.clip(sc / 4.6 / res, 0.7, 15)
    acc = np.zeros((H, W, 3))
    wt = np.zeros((H, W))
    edges = np.quantile(sig_px, np.linspace(0, 1, 9))
    for b in range(8):
        m = (sig_px >= edges[b]) & (sig_px <= edges[b + 1])
        a_ = np.zeros((H, W, 3))
        w_ = np.zeros((H, W))
        np.add.at(a_, (yi[m], xi[m]), col[m] * opg[m, None])
        np.add.at(w_, (yi[m], xi[m]), opg[m])
        s_ = sig_px[m].mean()
        acc += np.stack([gaussian_filter(a_[..., c], s_) for c in range(3)], -1)
        wt += gaussian_filter(w_, s_)
    img = acc / np.maximum(wt, 1e-09)[..., None]
    img[wt < 0.001] = 1
    ax.imshow(np.clip(img, 0, 1), extent=[lon0, lon0 + W * res, lat1 - H * res, lat1], interpolation='bilinear')
    ax.set_aspect('equal')
    ax.set_xlabel('longitude (°E)')
    ax.set_ylabel('latitude (°)')
    ax.set_title(f'Cornelia crater: {len(R)} Gaussians (colour = band depth, shading = brightness)', fontsize=13, weight='bold')
    sm = plt.cm.ScalarMappable(cmap=cmap)
    cb = fig.colorbar(sm, cax=fig.add_axes([0.35, 0.04, 0.3, 0.018]), orientation='horizontal')
    cb.set_label('pyroxene band depth (shallow → deep)')
    if a.map_only:
        ax.set_position([0.08, 0.14, 0.84, 0.78])
        cb.ax.set_position([0.3, 0.05, 0.4, 0.02])
        ax.set_title(f'Cornelia crater: {len(R)} Gaussians coloured by pyroxene band depth', fontsize=14, weight='bold')
        out = os.path.join(a.ms, 'crater_gaussian_map.png')
        fig.set_size_inches(11, 10)
        fig.savefig(out, dpi=130)
        print('saved', out)
        sys.exit()
    rng = np.random.default_rng(3)
    targets = [(q1, q2) for q1 in (5, 50, 95) for q2 in (10, 50, 90)] + [(99, 50)]
    picks = []
    for qd, qa in targets:
        cand = np.where((np.abs(dn - np.percentile(dn, qd)) < 0.04) & (np.abs(alb - np.percentile(alb, qa)) < 0.02))[0]
        if len(cand):
            picks.append(rng.choice(cand))
    picks = sorted(picks[:10], key=lambda i: -lat[i])
    left, right = ([p for p in picks if lon[p] < np.median(lon)], [p for p in picks if lon[p] >= np.median(lon)])
    ymax = np.percentile(R[picks], 100) * 1.1
    for side, lst, x0 in (('L', left, 0.03), ('R', right, 0.79)):
        h = 0.84 / max(len(lst), 1)
        for k, i in enumerate(sorted(lst, key=lambda i: -lat[i])):
            sa = fig.add_axes([x0, 0.92 - (k + 1) * h + 0.02, 0.17, h - 0.04])
            c = cmap(dn[i])
            sa.plot(WL, R[i], 'o-', color=c, lw=2, ms=4)
            sa.set_ylim(0, ymax)
            sa.set_title(f'lat {lat[i]:.2f}, lon {lon[i]:.2f}', fontsize=8.5)
            sa.tick_params(labelsize=7)
            sa.set_xticks([450, 650, 850])
            ax.plot(lon[i], lat[i], 'o', ms=11, mfc='none', mec='black', mew=2)
            xy_s = (965 if side == 'L' else 438, R[i][-1 if side == 'L' else 0])
            fig.add_artist(ConnectionPatch(xyA=xy_s, coordsA=sa.transData, xyB=(lon[i], lat[i]), coordsB=ax.transData, color='black', lw=0.8, alpha=0.6))
    fig.text(0.115, 0.02, 'spectra: I/F vs wavelength (nm)', ha='center', fontsize=9)
    out = os.path.join(a.ms, 'crater_gaussian_spectra.png')
    fig.savefig(out, dpi=120)
    print('saved', out)

def plot_crossval():
    import os, json
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ROOT = os.path.dirname(os.path.abspath(__file__))
    S = json.load(open(os.path.join(ROOT, 'output', 'cornelia_paper_ll', 'crossval', 'crossval_summary.json')))
    folds = S['per_fold']
    params = [('BS', 'band strength'), ('BC', 'band curvature'), ('BT', 'band tilt')]
    fig, ax = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    x = np.arange(len(folds))
    for a, (k, name) in zip(ax, params):
        m = [f[f'V1_{k}_r_model'] for f in folds.values()]
        b = [f[f'V1_{k}_r_baseline'] for f in folds.values()]
        a.bar(x - 0.2, m, 0.4, color='#2471a3', label='ours (per-Gaussian spectra)')
        a.bar(x + 0.2, b, 0.4, color='#bbbbbb', label='baseline (one average spectrum)')
        a.axhline(0, color='black', lw=0.8)
        a.set_xticks(x)
        a.set_xticklabels([f'hidden\nseq {i + 1}' for i in x], fontsize=9)
        a.set_title(f'{name} ({k})\nmean r: ours {np.mean(m):.2f}  vs  baseline {np.mean(b):.2f}', fontsize=12, weight='bold')
    ax[0].set_ylabel('correlation with the hidden images (r)')
    ax[0].set_ylim(-0.25, 1.05)
    ax[2].legend(loc='upper right', fontsize=9)
    fig.suptitle('Step 1: predicting colour images the model never saw (6-fold cross-validation)', fontsize=14, weight='bold')
    plt.tight_layout()
    out = os.path.join(ROOT, 'docs', 'figures', 'M_hidden_image_test.png')
    fig.savefig(out, dpi=130)
    print('saved', out)

def plot_lab_trend():
    import os, sys
    import numpy as np, torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from plyfile import PlyData
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    ROOT = os.path.dirname(os.path.abspath(__file__))
    ms = os.path.join(ROOT, 'output', 'cornelia_paper_ll', 'multispectral_30000_v4')
    v = PlyData.read(os.path.join(ROOT, 'output', 'cornelia_paper_ll', 'point_cloud', 'iteration_30000', 'point_cloud.ply'))['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float64)
    op = 1 / (1 + np.exp(-np.asarray(v['opacity'], dtype=np.float64)))
    d = torch.load(os.path.join(ms, 'band_albedo.pt'))
    R = d.get('band_iof_std', d['band_albedo']).numpy().astype(np.float64)
    lat, lon, _ = to_latlon(xyz)
    g = (lat >= PATCH[0]) & (lat <= PATCH[1]) & (lon >= PATCH[2]) & (lon <= PATCH[3]) & (op > 0.5) & (R[:, 3] > 0.02) & np.all(R > 0, 1)
    R, op = (R[g], op[g])
    BC = (R[:, 3] + R[:, 6]) / R[:, 5]
    BT = R[:, 5] / R[:, 6]
    w = op.sum()
    BC = BC - (op * BC).sum() / w + 2.9
    BT = BT - (op * BT).sum() / w + 0.92
    keep = (BC > 2.2) & (BC < 3.9) & (BT > 0.75) & (BT < 1.1)
    wn = op / w
    mx, my = ((wn * BC).sum(), (wn * BT).sum())
    slope = float((wn * (BC - mx) * (BT - my)).sum() / (wn * (BC - mx) ** 2).sum())
    print('clipped-range slope', np.polyfit(BC[keep], BT[keep], 1)[0])
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.hexbin(BC[keep], BT[keep], gridsize=70, cmap='Greys', mincnt=1, bins='log')
    col = {'eucrite': '#1f77b4', 'howardite': '#2ca02c', 'diogenite': '#d62728'}
    for n, ((bc, sbc), (bt, sbt)) in LAB.items():
        ax.add_patch(Ellipse((bc, bt), 2 * sbc, 2 * sbt, fc=col[n], alpha=0.25, ec=col[n], lw=2))
        ax.plot(bc, bt, 'o', ms=10, color=col[n])
        ax.text(bc + 0.05, bt + 0.012, n, color=col[n], fontsize=13, weight='bold')
    xs = np.array([2.3, 3.8])
    ax.plot(xs, 0.92 - 0.19 * (xs - 2.9), '--', color='black', lw=2.5, label='lab meteorites: slope −0.19')
    ax.plot(xs, 0.92 + slope * (xs - 2.9), '-', color='#e67e22', lw=2.5, label=f'our Gaussians: slope {slope:.2f}')
    ax.set_xlabel('band curvature BC  (→ deeper band)', fontsize=12)
    ax.set_ylabel('band tilt BT', fontsize=12)
    ax.set_xlim(2.2, 3.9)
    ax.set_ylim(0.75, 1.1)
    ax.legend(fontsize=12, loc='upper right')
    ax.set_title('Step 2: our Gaussians (grey) follow the lab meteorite trend', fontsize=13, weight='bold')
    plt.tight_layout()
    out = os.path.join(ROOT, 'docs', 'figures', 'N_lab_trend.png')
    fig.savefig(out, dpi=130)
    print('saved', out, slope)
COMMANDS = {'vir-groundtruth': vir_groundtruth, 'train': train, 'vir-compare': vir_compare, 'train-hapke': train_hapke, 'compose': compose, 'validate': validate, 'plot-crater': plot_crater, 'plot-crossval': plot_crossval, 'plot-lab-trend': plot_lab_trend}
if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit('usage: python ' + os.path.basename(__file__) + ' {' + '|'.join(COMMANDS) + '} [args]')
    COMMANDS[sys.argv.pop(1)]()
