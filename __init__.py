import json
import os
import torch
from utils.general_utils import build_rotation
from utils.sh_utils import SH2RGB
from gaussian_renderer import render

from .lambert import lambert
from .lommel_seeliger import lommel_seeliger
from .mcewen import mcewen
from .hapke import hapke, HapkeParams

MODELS = ("lambert", "lommel_seeliger", "lunar_lambert", "hapke")
DISK = {"lambert": lambert, "lommel_seeliger": lommel_seeliger, "lunar_lambert": mcewen}


def load_sun(source_path):
    with open(os.path.join(source_path, "sun.json")) as f:
        sun = json.load(f)
    return {k: torch.tensor(v, dtype=torch.float32, device="cuda") for k, v in sun.items()}


def albedo(gaussians):
    return SH2RGB(gaussians._features_dc[:, 0, :]).mean(dim=1)


def disk_function(model, cos_i, cos_e, phase_deg):
    if model not in DISK:
        raise ValueError(model)
    return DISK[model](1.0, cos_i, cos_e, phase_deg)


def hapke_reflectance(w, cos_i, cos_e, phase_deg, hp):
    return hapke(w, cos_i, cos_e, phase_deg, hp)


def gaussian_intensity(view, gaussians, sun_world, model, hapke=None):
    n = build_rotation(gaussians.get_rotation)[:, :, 2]
    to_cam = torch.nn.functional.normalize(view.camera_center[None] - gaussians.get_xyz, dim=1)
    n = torch.where((n * to_cam).sum(1, keepdim=True) < 0, -n, n)
    cos_i = (n @ sun_world).clamp(min=0)
    cos_e = (n * to_cam).sum(1).clamp(min=0)
    phase = torch.rad2deg(torch.acos((to_cam @ sun_world).clamp(-1, 1)))
    a = albedo(gaussians)
    valid = (a > 0) & ((cos_i + cos_e) > 1e-3)
    if model == "hapke":
        r = hapke_reflectance(a, cos_i, cos_e, phase, hapke)
    else:
        r = a.clamp(min=0) * disk_function(model, cos_i, cos_e, phase)
    return torch.where(valid, r, torch.zeros_like(r)), valid


def render_physics(view, gaussians, pipe, bg, sun_world, scale, bias, model, with_albedo=False, hapke=None):
    c, _ = gaussian_intensity(view, gaussians, sun_world, model, hapke)
    pkg = render(view, gaussians, pipe, bg, override_color=c[:, None].repeat(1, 3))
    pkg["render_raw"] = pkg["render"]
    pkg["render"] = scale * pkg["render"] + bias
    if with_albedo:
        a = albedo(gaussians).clamp(min=0)[:, None].repeat(1, 3)
        pkg["rend_albedo"] = render(view, gaussians, pipe, bg, override_color=a)["render"]
    return pkg


class ImageCorrection(torch.nn.Module):
    def __init__(self, names):
        super().__init__()
        self.index = {n: i for i, n in enumerate(names)}
        self.scale = torch.nn.Parameter(torch.ones(len(names), device="cuda"))
        self.bias = torch.nn.Parameter(torch.zeros(len(names), device="cuda"))

    def get(self, name):
        i = self.index[name]
        return self.scale[i], self.bias[i]
