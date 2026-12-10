"""The one configuration each tuned Mamba-3 kernel runs under.

Upstream tunes a kernel on its first call, over the candidates its file lists, and keeps the
fastest. Candidates differ in rounding, and on the kernels that carry a state from chunk to
chunk in more than rounding, so two runs of one seed part wherever the timing picks another.
Here a kernel holds one candidate, the one named below: a run's bytes are a function of its
inputs and of this file, with nothing named from outside and no cache file read.

Every configuration named is single-stage. Software pipelining over more stages moves the
results of the kernels that carry a state, and corrupts the forward kernel's on Blackwell
cards (`_prune_mamba3_siso_fwd_configs`). Warps, registers and chunk sizes are those tuning
kept, at their single-stage setting.
"""

from __future__ import annotations

import triton

#: Kernel -> its meta-parameters, stages, warps and register cap.
NAMED: dict[str, tuple[dict[str, int], int, int, int | None]] = {
    "angle_dt_fwd_kernel": ({}, 1, 8, None),
    "angle_dt_bwd_kernel": ({}, 1, 8, None),
    "mamba3_siso_fwd_kernel": ({}, 1, 4, None),
    "mamba3_siso_bwd_kernel_dzdo": ({"CHUNK_SIZE": 64}, 1, 8, 128),
    "mamba3_siso_bwd_kernel_dqkv": ({}, 1, 4, 256),
    "mamba3_siso_bwd_kernel_rotary_bias_angles": ({}, 1, 8, None),
    "mamba3_siso_bwd_kernel_ddt_dtrap_dinput_states": ({"CHUNK_SIZE": 256}, 1, 8, 256),
}


def named(kernel: str, candidates: list[triton.Config]) -> list[triton.Config]:
    """Return the kernel's named configuration alone, taken from upstream's own candidates.

    Raises:
        ValueError: when no candidate, or more than one, is the configuration named.
    """
    kwargs, stages, warps, maxnreg = NAMED[kernel]
    chosen = [
        candidate
        for candidate in candidates
        if candidate.kwargs == kwargs
        and candidate.num_stages == stages
        and candidate.num_warps == warps
        and candidate.maxnreg == maxnreg
    ]
    if len(chosen) != 1:
        raise ValueError(
            f"{kernel}: {len(chosen)} of the {len(candidates)} candidates its file lists are "
            f"the configuration named_configs.py names ({NAMED[kernel]}). Name one of the "
            "candidates the kernel's autotune decorator lists."
        )
    return chosen
