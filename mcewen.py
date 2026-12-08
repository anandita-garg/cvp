import torch


def mcewen(albedo, cos_i, cos_e, phase):
    weight = torch.exp(-phase / 60.0)
    lommel = 2 * cos_i / (cos_i + cos_e).clamp(min=1e-6)
    return albedo * ((1 - weight) * cos_i + weight * lommel)
