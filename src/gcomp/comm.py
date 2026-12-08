"""Collectives with byte accounting.

Every compressor talks to the other workers only through :class:`Comm`, so the bytes it
puts on the wire are counted in one place. Two numbers are kept per step:

* ``payload`` — bytes this worker contributes (the size of its message);
* ``ring`` — bytes this worker *sends* under the standard ring algorithms:
  all-reduce of n bytes sends 2(W−1)/W · n (reduce-scatter + all-gather), and
  all-gather of an n-byte message from each worker sends (W−1) · n.

The second is what limits step time on a bandwidth-bound link, and it is where
all-gather-based compressors (Top-k, QSGD, sign) lose ground as W grows: their traffic
grows linearly in W, while all-reduce traffic stays below 2n.
"""

from __future__ import annotations

import torch
import torch.distributed as dist


class Comm:
    def __init__(self, world: int = 1):
        self.world = world
        self.payload = 0
        self.ring = 0

    def reset(self) -> tuple[int, int]:
        out = (self.payload, self.ring)
        self.payload = self.ring = 0
        return out

    def _nbytes(self, t: torch.Tensor) -> int:
        return t.numel() * t.element_size()

    def all_reduce_mean(self, t: torch.Tensor) -> torch.Tensor:
        """In-place mean over workers. Only linear payloads can use this."""
        n = self._nbytes(t)
        self.payload += n
        self.ring += 2 * (self.world - 1) * n // self.world
        if self.world > 1:
            dist.all_reduce(t)
            t /= self.world
        return t

    def all_gather(self, t: torch.Tensor) -> list[torch.Tensor]:
        """Every worker's tensor (same shape and dtype on all workers)."""
        n = self._nbytes(t)
        self.payload += n
        self.ring += (self.world - 1) * n
        if self.world == 1:
            return [t]
        out = [torch.empty_like(t) for _ in range(self.world)]
        dist.all_gather(out, t.contiguous())
        return out
