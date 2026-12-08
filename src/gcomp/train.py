"""Data-parallel training with a pluggable gradient compressor, on real collectives.

    python -m gcomp.train --world 4 --steps 1500 --compressors none powersgd4 topk0.01

Each compressor run spawns ``--world`` worker processes joined by a gloo process group.
Every worker samples its own batches, computes its gradient, and calls
``compressor.reduce``, which communicates only through :class:`gcomp.comm.Comm`. All
workers then apply the same AdamW step. At the end, the workers all-gather a checksum of
their parameters, which proves that compression did not desynchronise the replicas.

Every run writes ``<out>/<name>.json`` with the validation curve, bytes per step
(payload and ring traffic), compute and communication time per step, and the replica
checksum spread.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from . import compressors, data
from .comm import Comm
from .model import GPT


def lr_at(step, steps, lr, warmup):
    if step < warmup:
        return lr * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


@torch.no_grad()
def evaluate(model, val, a, n=48):
    model.eval()
    g = torch.Generator().manual_seed(1234)
    tot = 0.0
    for _ in range(n // 16):
        x, y = data.batch(val, 16, a.ctx, g)
        tot += model(x, y).item()
    model.train()
    return tot / (n // 16)


def worker(rank, a, name, store, out_path):
    torch.set_num_threads(a.threads)
    if a.world > 1:
        dist.init_process_group(
            "gloo", init_method="file:///" + store.replace("\\", "/"), rank=rank, world_size=a.world
        )
    torch.manual_seed(a.seed)  # identical initial weights on every worker
    model = GPT(d=a.d, layers=a.layers, heads=a.heads, ctx=a.ctx)
    params = [p for p in model.parameters()]
    n_params = sum(p.numel() for p in params)
    if a.opt == "adamw":
        opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    else:  # momentum SGD, the setting of the PowerSGD and EF-signSGD papers
        opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, nesterov=True)
    comp = compressors.make(name, seed=a.seed)
    comm = Comm(a.world)
    train, val, info = data.load(a.max_bytes)
    gen = torch.Generator().manual_seed(a.seed * 100 + rank + 1)
    curve, losses = [], []
    t_comp = t_comm = 0.0
    payload = ring = 0
    for step in range(a.steps):
        t0 = time.perf_counter()
        x, y = data.batch(train, a.bs, a.ctx, gen)
        loss = model(x, y)
        opt.zero_grad(set_to_none=False)
        loss.backward()
        grads = [p.grad for p in params]
        t1 = time.perf_counter()
        comp.reduce(grads, comm)
        t2 = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for gr in opt.param_groups:
            gr["lr"] = lr_at(step, a.steps, a.lr, a.warmup)
        opt.step()
        t_comp += t1 - t0 + time.perf_counter() - t2
        t_comm += t2 - t1
        pb, rb = comm.reset()
        payload += pb
        ring += rb
        losses.append(loss.item())
        if rank == 0 and ((step + 1) % a.eval_every == 0 or step + 1 == a.steps):
            v = evaluate(model, val, a)
            tl = sum(losses[-a.eval_every :]) / len(losses[-a.eval_every :])
            curve.append({"step": step + 1, "train": tl, "val": v})
            print(f"[{name}] step {step + 1} train {tl:.4f} val {v:.4f}", flush=True)
    # replica consistency: every worker's parameter checksum
    cs = torch.tensor([sum(p.double().sum().item() for p in params)], dtype=torch.float64)
    sums = [cs] if a.world == 1 else [torch.empty_like(cs) for _ in range(a.world)]
    if a.world > 1:
        dist.all_gather(sums, cs)
    if rank == 0:
        sums = [s.item() for s in sums]
        res = {
            "compressor": name,
            "world": a.world,
            "n_params": n_params,
            "steps": a.steps,
            "final_val": curve[-1]["val"],
            "best_val": min(c["val"] for c in curve),
            "curve": curve,
            "payload_bytes_per_step": payload / a.steps,
            "ring_bytes_per_step": ring / a.steps,
            "dense_bytes_per_step": 4 * n_params,
            "compression": 4 * n_params / (payload / a.steps),
            "compute_ms_per_step": 1000 * t_comp / a.steps,
            "comm_ms_per_step": 1000 * t_comm / a.steps,
            "replica_checksum_spread": max(sums) - min(sums),
            "corpus": info,
            "config": {k: v for k, v in vars(a).items() if k != "compressors"},
        }
        with open(out_path, "w") as f:
            json.dump(res, f, indent=1)
    if a.world > 1:
        dist.destroy_process_group()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--compressors", nargs="+", default=["none", "powersgd4"])
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=16, help="sequences per worker per step")
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--opt", choices=["adamw", "sgd"], default="adamw")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--max-bytes", type=int, default=12_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/run")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    for name in a.compressors:
        path = os.path.join(a.out, f"{name}.json")
        if os.path.exists(path):
            print(f"[{name}] done, skipping", flush=True)
            continue
        t = time.time()
        store = tempfile.mktemp(prefix="gcomp_")
        if a.world == 1:
            worker(0, a, name, store, path)
        else:
            mp.spawn(worker, args=(a, name, store, path), nprocs=a.world)
        print(f"[{name}] finished in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
