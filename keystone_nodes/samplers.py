"""Keystone power_shift scheduler registration and MiniMax H3 Turbo sampler preset."""
from __future__ import annotations

import comfy.samplers
import numpy
import torch
from comfy.k_diffusion import sampling as k_diffusion_sampling
from comfy.samplers import SCHEDULER_HANDLERS, SCHEDULER_NAMES, SchedulerHandler
from comfy_api.latest import io


def power_shift_sigmas(
    model_sampling,
    steps: int,
    power: float = 1.25,
    midpoint_shift: float = 0.9,
) -> torch.Tensor:
    """Power-shaped sigma schedule for MiniMax H3 turbo/ref2va generation."""
    if steps < 1:
        raise ValueError("steps must be at least 1")
    total_timesteps = len(model_sampling.sigmas) - 1
    x = numpy.linspace(0, 1, steps, endpoint=False)
    x = x**midpoint_shift
    ts_normalized = (1 - x**power) ** power
    timesteps = numpy.rint(ts_normalized * total_timesteps)

    sigmas: list[float] = []
    last_t = -1
    for timestep in timesteps:
        idx = min(int(timestep), total_timesteps)
        if idx != last_t:
            sigmas.append(float(model_sampling.sigmas[idx]))
        last_t = idx

    sigmas.append(0.0)
    return torch.FloatTensor(sigmas)


def register_power_shift_scheduler() -> None:
    """Register 'power_shift' into ComfyUI BasicScheduler handlers if not already present."""
    name = "power_shift"
    if name not in SCHEDULER_HANDLERS:
        SCHEDULER_HANDLERS[name] = SchedulerHandler(handler=power_shift_sigmas, use_ms=True)
    if name not in SCHEDULER_NAMES:
        SCHEDULER_NAMES.append(name)


def _er_sde_ode_sampler():
    """Deterministic ER-SDE ODE sampler (s_noise=0, max_stage=3) for MiniMax H3 turbo."""
    return comfy.samplers.KSAMPLER(
        k_diffusion_sampling.sample_er_sde,
        extra_options={"s_noise": 0.0, "max_stage": 3},
    )


class KeystoneTurboPreset(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="KeystoneTurboPreset",
            display_name="Keystone H3 Turbo Preset",
            category="Keystone/Samplers",
            description="Deterministic ER-SDE ODE sampler paired with power_shift sigmas for MiniMax H3 turbo.",
            inputs=[
                io.Model.Input("model"),
                io.Int.Input("steps", default=8, min=1, max=100),
                io.Float.Input("power", default=1.25, min=0.1, max=5.0, step=0.05),
                io.Float.Input("midpoint_shift", default=0.9, min=0.1, max=3.0, step=0.05),
                io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01),
            ],
            outputs=[
                io.Sampler.Output(display_name="SAMPLER"),
                io.Sigmas.Output(display_name="SIGMAS"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        steps: int = 8,
        power: float = 1.25,
        midpoint_shift: float = 0.9,
        denoise: float = 1.0,
    ) -> io.NodeOutput:
        if not 0.0 <= denoise <= 1.0:
            raise ValueError("denoise must be between 0.0 and 1.0")
        if denoise <= 0.0:
            return io.NodeOutput(_er_sde_ode_sampler(), torch.FloatTensor([]))
        total_steps = steps if denoise >= 1.0 else int(steps / denoise)
        ms = model.get_model_object("model_sampling")
        sigmas = power_shift_sigmas(ms, total_steps, power=power, midpoint_shift=midpoint_shift).cpu()
        return io.NodeOutput(_er_sde_ode_sampler(), sigmas[-(steps + 1) :])


register_power_shift_scheduler()
