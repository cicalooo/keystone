"""Keystone custom flow-matching schedulers (power_shift, flow_turbo)."""
from __future__ import annotations

import torch
from comfy.samplers import SCHEDULER_HANDLERS, SCHEDULER_NAMES, SchedulerHandler


def power_shift_sigmas(
    model_sampling,
    steps: int,
    power: float = 1.25,
    midpoint_shift: float = 0.9,
) -> torch.Tensor:
    """Smooth power-warped sigma schedule without step quantization collisions."""
    steps = int(steps)
    if steps <= 0:
        return torch.zeros(1, dtype=torch.float32)

    t_max = float(model_sampling.timestep(model_sampling.sigma_max))
    u = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64)
    w = (1.0 - u) ** float(power)
    if midpoint_shift != 1.0:
        ms_c = max(0.25, min(4.0, float(midpoint_shift)))
        w = (w * ms_c) / (1.0 + (ms_c - 1.0) * w)

    ts = (w * t_max).clamp(0.0, t_max).to(dtype=torch.float32)
    sigs = model_sampling.sigma(ts).to(device="cpu", dtype=torch.float32).clone()
    sigs[0] = float(model_sampling.sigma_max)
    sigs[-1] = 0.0
    return sigs


def flow_turbo_sigmas(model_sampling, steps: int) -> torch.Tensor:
    """Low-step Rectified Flow Turbo schedule for shifted-flow video models."""
    return power_shift_sigmas(model_sampling, steps, power=1.45, midpoint_shift=0.65)


def register_keystone_schedulers() -> None:
    """Register Keystone custom schedulers into ComfyUI BasicScheduler handlers."""
    for name, fn in (
        ("power_shift", power_shift_sigmas),
        ("flow_turbo", flow_turbo_sigmas),
    ):
        if name not in SCHEDULER_HANDLERS:
            SCHEDULER_HANDLERS[name] = SchedulerHandler(handler=fn, use_ms=True)
        if name not in SCHEDULER_NAMES:
            SCHEDULER_NAMES.append(name)


register_power_shift_scheduler = register_keystone_schedulers

register_keystone_schedulers()
