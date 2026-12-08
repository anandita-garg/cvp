def lommel_seeliger(albedo, cos_i, cos_e, phase):
    return albedo * 2 * cos_i / (cos_i + cos_e).clamp(min=1e-6)
