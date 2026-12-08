import torch


class HapkeParams(torch.nn.Module):
    def __init__(self, xi=-0.24, B0=1.7, h=0.07):
        super().__init__()
        self.register_buffer("xi", torch.tensor(xi, device="cuda"))
        self.register_buffer("B0", torch.tensor(B0, device="cuda"))
        self.register_buffer("h", torch.tensor(h, device="cuda"))


def phase_function(g, xi):
    return (1 - xi ** 2) / (1 + 2 * xi * torch.cos(g) + xi ** 2) ** 1.5


def opposition_surge(g, B0, h):
    return B0 / (1 + torch.tan(g / 2) / h)


def h_function(x, w):
    return (1 + 2 * x) / (1 + 2 * x * torch.sqrt(1 - w))


def hapke(albedo, cos_i, cos_e, phase, params):
    w = albedo.clamp(1e-3, 0.999)
    g = torch.deg2rad(phase)
    P = phase_function(g, params.xi)
    B = opposition_surge(g, params.B0, params.h)
    multiple = h_function(cos_i, w) * h_function(cos_e, w) - 1
    return w * cos_i / (cos_i + cos_e).clamp(min=1e-6) * ((1 + B) * P + multiple)
