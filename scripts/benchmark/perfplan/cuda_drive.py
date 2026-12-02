"""Experimental Torch CUDA batch with one fused Triton launch per rollout."""

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _integrate_cuda(
    sequences,
    parameters,
    states,
    lengths,
    samples: tl.constexpr,
    horizon: tl.constexpr,
    steps: tl.constexpr,
    block: tl.constexpr,
):
    sample = tl.program_id(0) * block + tl.arange(0, block)
    valid = sample < samples
    v = tl.full((block,), 0, tl.float64) + tl.load(parameters)
    w = tl.full((block,), 0, tl.float64) + tl.load(parameters + 1)
    dt = tl.load(parameters + 2)
    min_v = tl.load(parameters + 3)
    max_v = tl.load(parameters + 4)
    max_w = tl.load(parameters + 5)
    accel = tl.load(parameters + 6)
    decel = tl.load(parameters + 7)
    angular_accel = tl.load(parameters + 8)
    radius = tl.load(parameters + 9)
    axle = tl.load(parameters + 10)
    x = tl.full((block,), 0, tl.float64)
    y = tl.full((block,), 0, tl.float64)
    yaw = tl.full((block,), 0, tl.float64)
    length = tl.full((block,), 0, tl.int32)
    diff = axle * w / 2.0
    left, right = libdevice.div_rn(v - diff, radius), libdevice.div_rn(v + diff, radius)
    for step in range(steps):
        in_horizon = step < horizon
        active = valid & (in_horizon | (tl.abs(v) > tl.full((), 1e-9, tl.float64)))
        action = sequences + sample * horizon * 2 + step * 2
        target_v = tl.load(action, mask=valid & in_horizon, other=0.0)
        target_w = tl.load(action + 1, mask=valid & in_horizon, other=0.0)
        change_v = tl.clamp(libdevice.div_rn(target_v - v, dt), -decel, accel) * dt
        change_w = tl.clamp(libdevice.div_rn(target_w - w, dt), -angular_accel, angular_accel) * dt
        v = tl.where(active, tl.clamp(v + change_v, min_v, max_v), v)
        w = tl.clamp(w + change_w, -max_w, max_w)
        diff = axle * w / 2.0
        next_left, next_right = (
            libdevice.div_rn(v - diff, radius),
            libdevice.div_rn(v + diff, radius),
        )
        avg_left = (left + next_left) / 2.0
        avg_right = (right + next_right) / 2.0
        distance = radius * ((avg_left + avg_right) / 2.0) * dt
        next_yaw = yaw + libdevice.div_rn(radius, axle) * (avg_right - avg_left) * dt
        mid_yaw = (yaw + next_yaw) / 2.0
        x += distance * libdevice.cos(mid_yaw)
        y += distance * libdevice.sin(mid_yaw)
        yaw = next_yaw
        left, right = next_left, next_right
        output = states + (sample * steps + step) * 5
        tl.store(output, x, mask=active)
        tl.store(output + 1, y, mask=active)
        tl.store(output + 2, yaw, mask=active)
        tl.store(output + 3, v, mask=active)
        tl.store(output + 4, w, mask=active)
        length += active.to(tl.int32)
    tl.store(lengths + sample, length, mask=valid)


def integrate_cuda(
    sequences: np.ndarray,
    speed: float,
    angular_speed: float,
    dt: float,
    params: tuple[float, ...],
    tail: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Move the host batch to CUDA and return synchronized float64 trajectories."""
    samples, horizon, _ = sequences.shape
    if not torch.cuda.is_available():
        raise RuntimeError("The CUDA rollout requires a working Torch CUDA installation")
    steps = horizon + tail
    commands = torch.as_tensor(sequences, device="cuda", dtype=torch.float64).contiguous()
    parameters = torch.tensor(
        (speed, angular_speed, dt, *params), device="cuda", dtype=torch.float64
    )
    states = torch.empty((samples, steps, 5), device="cuda", dtype=torch.float64)
    lengths = torch.empty(samples, device="cuda", dtype=torch.int32)
    block = 32
    _integrate_cuda[(triton.cdiv(samples, block),)](
        commands,
        parameters,
        states,
        lengths,
        samples,
        horizon,
        steps,
        block,
        enable_fp_fusion=False,
        num_warps=1,
    )
    host_states, host_lengths = states.cpu().numpy(), lengths.cpu().numpy()
    if np.any(np.abs(host_states[np.arange(samples), host_lengths - 1, 3]) > 1e-9):
        raise ValueError("braking did not stop inside the allocated CUDA tail")
    return host_states, host_lengths
