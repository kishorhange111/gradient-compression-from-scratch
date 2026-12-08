"""Multi-process checks of the compressors on real gloo collectives (used by the tests).

Each worker builds its own gradients. It then runs every compressor and saves what it
got back, so the test can compare workers with each other and with the exact mean.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from . import compressors
from .comm import Comm

NAMES = ["none", "powersgd2", "topk0.1", "randomk0.1", "qsgd7", "qsgd127", "signsgd"]


def worker_grads(rank: int) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(100 + rank)
    u = torch.randn(24, 1, generator=g)
    v = torch.randn(1, 16, generator=g)
    return [u @ v, torch.randn(16, generator=g), torch.randn(8, 6, 2, generator=g)]


def run(rank: int, world: int, store: str, out: str) -> None:
    dist.init_process_group(
        "gloo", init_method="file:///" + store.replace("\\", "/"), rank=rank, world_size=world
    )
    res = {}
    for name in NAMES:
        comp = compressors.make(name, seed=3)
        comm = Comm(world)
        steps = []
        for _ in range(3):
            grads = [t.clone() for t in worker_grads(rank)]
            comp.reduce(grads, comm)
            steps.append([t.clone() for t in grads])
        res[name] = {"steps": steps, "bytes": comm.reset()}
    torch.save(res, f"{out}/rank{rank}.pt")
    dist.destroy_process_group()
