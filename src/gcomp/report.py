"""Summarise a results directory as a markdown table.

    python -m gcomp.report results/gpt-stdlib-w4

Bytes are per worker per step. "Ring traffic at W" scales the measured payload with
the ring formulas in :mod:`gcomp.comm`: all-reduce compressors (none, PowerSGD, Random-k)
send 2(W−1)/W × payload, and all-gather compressors send (W−1) × payload. It is a
projection from the measured message size, not a measurement at W workers.
"""

from __future__ import annotations

import glob
import json
import os
import sys

ALL_REDUCE = ("none", "powersgd", "randomk")


def ring_at(r: dict, W: int) -> float:
    p = r["payload_bytes_per_step"]
    linear = r["compressor"].startswith(ALL_REDUCE)
    return 2 * (W - 1) / W * p if linear else (W - 1) * p


def rows(path: str) -> list[dict]:
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(path, "*.json")))]


def table(path: str) -> str:
    rs = sorted(rows(path), key=lambda r: r["final_val"])
    base = next(r for r in rs if r["compressor"] == "none")
    out = [
        "| compressor | val loss | Δ vs none | payload KB | compression | ring KB, W=4 | "
        "ring KB, W=64 | replicas equal |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rs:
        dv = r["final_val"] - base["final_val"]
        out.append(
            f"| {r['compressor']} | {r['final_val']:.3f} | {dv:+.3f}"
            f" | {r['payload_bytes_per_step'] / 1e3:.0f} | {r['compression']:.1f}×"
            f" | {ring_at(r, 4) / 1e3:.0f} | {ring_at(r, 64) / 1e3:.0f}"
            f" | {'yes' if r['replica_checksum_spread'] == 0 else 'NO'} |"
        )
    return "\n".join(out)


if __name__ == "__main__":
    print(table(sys.argv[1] if len(sys.argv) > 1 else "results/gpt-stdlib-w4"))
