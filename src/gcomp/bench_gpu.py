"""What compression costs in compute, and the link speed where it stops paying.

    python -m gcomp.bench_gpu --layers 8 --out results/gpu-cost.json

Gradients shaped like ``--layers`` transformer blocks at d = 2048 (qkv 2048×6144, out
2048×2048, up 2048×8192, down 8192×2048: 50M parameters per block) are compressed and
decompressed by each compressor on one device, with no network (``Comm(world=1)``).
The timed region is a full ``reduce`` call: flatten, error feedback, encode, decode.

For W workers on a ring, compression saves Δt = (dense ring bytes − compressed ring
bytes) / B of transfer time on a link of B bytes/s, and spends t_c of compute. It pays
only while t_c < Δt, i.e. below the **break-even bandwidth**

    B* = (dense ring bytes − compressed ring bytes) / t_c.

On links faster than B*, sending fp32 is faster. A compressor whose all-gather traffic at
W exceeds the dense all-reduce never pays at any bandwidth (B* ≤ 0).
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from . import compressors
from .comm import Comm
from .report import ALL_REDUCE

SHAPES = [(2048, 6144), (2048, 2048), (2048, 8192), (8192, 2048)]


def ring_bytes(name: str, payload: float, W: int) -> float:
    return 2 * (W - 1) / W * payload if name.startswith(ALL_REDUCE) else (W - 1) * payload


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--scale", type=int, default=1, help="divide every dimension (for tests)")
    ap.add_argument("--world", type=int, default=8, help="W for the ring traffic model")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument(
        "--compressors",
        nargs="+",
        default=["none", "powersgd4", "powersgd1", "topk0.01", "randomk0.01", "qsgd7", "signsgd"],
    )
    ap.add_argument("--out", default="results/gpu-cost.json")
    a = ap.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device=dev).manual_seed(0)
    shapes = [(n // a.scale, m // a.scale) for n, m in SHAPES] * a.layers
    grads0 = [torch.randn(*s, generator=g, device=dev) for s in shapes]
    n = sum(t.numel() for t in grads0)
    dense_ring = ring_bytes("none", 4 * n, a.world)
    rows = []
    for name in a.compressors:
        comp = compressors.make(name)
        comm = Comm(1)
        grads = [t.clone() for t in grads0]
        for _ in range(2):  # warm-up: allocations, PowerSGD Q, EF buffers
            for t, t0 in zip(grads, grads0, strict=True):
                t.copy_(t0)
            comp.reduce(grads, comm)
        comm.reset()
        times = []
        for _ in range(a.iters):
            for t, t0 in zip(grads, grads0, strict=True):
                t.copy_(t0)
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            comp.reduce(grads, comm)
            if dev == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        payload = comm.reset()[0] / a.iters
        tc = sorted(times)[len(times) // 2]
        cr = ring_bytes(name, payload, a.world)
        saved = dense_ring - cr
        row = {
            "compressor": name,
            "compute_ms": 1000 * tc,
            "payload_MB": payload / 1e6,
            "ring_MB": cr / 1e6,
            "breakeven_Gbps": (8 * saved / tc / 1e9) if (saved > 0 and name != "none") else None,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        del grads
        if dev == "cuda":
            torch.cuda.empty_cache()
    res = {
        "device": torch.cuda.get_device_name() if dev == "cuda" else "cpu",
        "torch": torch.__version__,
        "params": n,
        "world_model": a.world,
        "dense_ring_MB": dense_ring / 1e6,
        "rows": rows,
    }
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
