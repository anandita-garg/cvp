import json
import os
import torch
from utils.general_utils import build_rotation
from utils.sh_utils import SH2RGB
from gaussian_renderer import render
import sys
from random import randint
from argparse import ArgumentParser
from tqdm import tqdm
from utils.loss_utils import l1_loss, ssim
from utils.image_utils import psnr
from utils.general_utils import safe_state
from scene import Scene, GaussianModel
from arguments import ModelParams, PipelineParams, OptimizationParams
from train import prepare_output_and_logger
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

class ImageCorrection(torch.nn.Module):

    def __init__(self, names):
        super().__init__()
        self.index = {n: i for i, n in enumerate(names)}
        self.scale = torch.nn.Parameter(torch.ones(len(names), device='cuda'))
        self.bias = torch.nn.Parameter(torch.zeros(len(names), device='cuda'))

    def get(self, name):
        i = self.index[name]
        return (self.scale[i], self.bias[i])

def keep_awake():
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(2147483648 | 1)

def training(dataset, opt, pipe, model, testing_iterations, saving_iterations, correction_lr, resume_iteration=0):
    keep_awake()
    prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    if resume_iteration:
        scene = Scene(dataset, gaussians, load_iteration=resume_iteration, shuffle=False)
        gaussians.spatial_lr_scale = scene.cameras_extent
        gaussians.max_radii2D = torch.zeros(gaussians.get_xyz.shape[0], device='cuda')
    else:
        scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    sun = load_sun(dataset.source_path)
    train_cams = scene.getTrainCameras()
    correction = ImageCorrection([c.image_name for c in train_cams])
    if resume_iteration:
        saved = torch.load(os.path.join(dataset.model_path, f'image_correction_{resume_iteration}.pt'))
        with torch.no_grad():
            for i, n in enumerate(saved['names']):
                correction.scale[correction.index[n]] = saved['scale'][i]
                correction.bias[correction.index[n]] = saved['bias'][i]
    hapke = HapkeParams() if model == 'hapke' else None
    if hapke is not None and resume_iteration:
        hapke.load_state_dict(torch.load(os.path.join(dataset.model_path, f'hapke_params_{resume_iteration}.pt')))
    corr_opt = torch.optim.Adam(list(correction.parameters()) + (list(hapke.parameters()) if hapke else []), lr=correction_lr)
    with open(os.path.join(dataset.model_path, 'reflectance.json'), 'w') as f:
        json.dump({'model': model, 'correction_lr': correction_lr}, f)
    background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device='cuda')
    viewpoint_stack = None
    ema_loss = ema_normal = 0.0
    progress = tqdm(range(opt.iterations), desc='Training progress', initial=resume_iteration)
    for iteration in range(resume_iteration + 1, opt.iterations + 1):
        gaussians.update_learning_rate(iteration)
        if not viewpoint_stack:
            viewpoint_stack = train_cams.copy()
        cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
        scale, bias = correction.get(cam.image_name)
        pkg = render_physics(cam, gaussians, pipe, background, sun[cam.image_name], scale, bias, model, hapke=hapke)
        image, viewspace_points, visibility, radii = (pkg['render'], pkg['viewspace_points'], pkg['visibility_filter'], pkg['radii'])
        gt = cam.original_image.cuda()
        Ll1 = l1_loss(image, gt)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt))
        lambda_normal = opt.lambda_normal if iteration > 7000 else 0.0
        lambda_dist = opt.lambda_dist if iteration > 3000 else 0.0
        normal_error = (1 - (pkg['rend_normal'] * pkg['surf_normal']).sum(dim=0))[None]
        normal_loss = lambda_normal * normal_error.mean()
        dist_loss = lambda_dist * pkg['rend_dist'].mean()
        (loss + normal_loss + dist_loss).backward()
        with torch.no_grad():
            ema_loss = 0.4 * loss.item() + 0.6 * ema_loss
            ema_normal = 0.4 * normal_loss.item() + 0.6 * ema_normal
            if iteration % 10 == 0:
                progress.set_postfix({'Loss': f'{ema_loss:.5f}', 'distort': f'{dist_loss.item():.5f}', 'normal': f'{ema_normal:.5f}', 'Points': f'{len(gaussians.get_xyz)}'})
                progress.update(10)
            if iteration in testing_iterations:
                report(iteration, scene, gaussians, pipe, background, sun, correction, model, hapke)
            if iteration in saving_iterations:
                print(f'\n[ITER {iteration}] Saving Gaussians')
                scene.save(iteration)
                torch.save({'names': list(correction.index), 'scale': correction.scale.detach().cpu(), 'bias': correction.bias.detach().cpu()}, os.path.join(dataset.model_path, f'image_correction_{iteration}.pt'))
                if hapke is not None:
                    torch.save(hapke.state_dict(), os.path.join(dataset.model_path, f'hapke_params_{iteration}.pt'))
            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility] = torch.max(gaussians.max_radii2D[visibility], radii[visibility])
                gaussians.add_densification_stats(viewspace_points, visibility)
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, opt.opacity_cull, scene.cameras_extent, size_threshold)
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                corr_opt.step()
                corr_opt.zero_grad(set_to_none=True)
    progress.close()

@torch.no_grad()
def report(iteration, scene, gaussians, pipe, bg, sun, correction, model, hapke=None):
    configs = {'test': scene.getTestCameras(), 'train': [scene.getTrainCameras()[i % len(scene.getTrainCameras())] for i in range(5, 30, 5)]}
    for name, cams in configs.items():
        if not cams:
            continue
        total = 0.0
        for cam in cams:
            if cam.image_name in correction.index:
                s, b = correction.get(cam.image_name)
            else:
                s, b = (correction.scale.mean(), correction.bias.mean())
            img = render_physics(cam, gaussians, pipe, bg, sun[cam.image_name], s, b, model, hapke=hapke)['render'].clamp(0, 1)
            total += psnr(img, cam.original_image.cuda().clamp(0, 1)).mean().double()
        print(f'\n[ITER {iteration}] Evaluating {name}: PSNR {total / len(cams)}')
    if hapke is not None:
        print(f'[ITER {iteration}] Hapke xi={hapke.xi.item():.3f} B0={hapke.B0.item():.2f} h={hapke.h.item():.3f}')
    torch.cuda.empty_cache()
if __name__ == '__main__':
    parser = ArgumentParser()
    lp, op, pp = (ModelParams(parser), OptimizationParams(parser), PipelineParams(parser))
    parser.add_argument('--reflectance', choices=MODELS, default='lambert')
    parser.add_argument('--correction_lr', type=float, default=0.001)
    parser.add_argument('--test_iterations', nargs='+', type=int, default=[7000, 30000])
    parser.add_argument('--save_iterations', nargs='+', type=int, default=[7000, 30000])
    parser.add_argument('--quiet', action='store_true')
    parser.add_argument('--resume_iteration', type=int, default=0, help='continue from point_cloud/iteration_N')
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    safe_state(args.quiet)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.reflectance, args.test_iterations, args.save_iterations, args.correction_lr, args.resume_iteration)
    print('\nTraining complete.')
