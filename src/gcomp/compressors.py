"""Gradient compressors for data-parallel SGD.

Each compressor has one method, ``reduce(grads, comm)``. It takes this worker's gradients
(a list of tensors, one per parameter) and overwrites them in place with the aggregated
update that every worker will apply. All workers end with identical tensors, so an
identical optimizer step keeps the replicas in sync. The tests check this.

**Error feedback (EF).** A biased compressor C (Top-k, sign, low-rank) drops part of the
gradient every step. EF keeps what was dropped in a local residual e and adds it back
next step: p = g + e, send C(p), and set e ← p − decompress(C(p)). Nothing is lost, only
delayed. With EF, biased compressors converge at the rate of uncompressed SGD (Stich et
al. 2018; Karimireddy et al. 2019). Without EF, Top-k at 1% can stall. Each EF
compressor here takes ``ef=False`` for that ablation.

Compressors, and how they aggregate:

========== ============================ ========================= ===============
name       message                      aggregation               bytes / element
========== ============================ ========================= ===============
none       fp32 gradient                all-reduce                4
powersgd   P (n×r), Q (m×r) per matrix  all-reduce (linear)       4r(n+m)/(nm)
randomk    k values at shared indices   all-reduce (linear)       4k/d
topk       k (index, value) pairs       all-gather                8k/d
qsgd       4- or 8-bit levels + norms   all-gather                ½ or 1 (+ norms)
signsgd    1 sign bit + one scale       all-gather                1/8
========== ============================ ========================= ===============

PowerSGD and Random-k (with indices drawn from a seed every worker shares) are *linear*
in the gradient: the mean of the messages is the message of the mean, so a plain
all-reduce aggregates them. The others need an all-gather, whose traffic grows with the
number of workers (see :mod:`gcomp.comm`).
"""

from __future__ import annotations

import torch

from .comm import Comm


def _flat(grads: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([g.reshape(-1) for g in grads])


def _unflat(flat: torch.Tensor, grads: list[torch.Tensor]) -> None:
    i = 0
    for g in grads:
        n = g.numel()
        g.copy_(flat[i : i + n].view_as(g))
        i += n


class NoCompression:
    """Baseline: one fp32 all-reduce of the flattened gradient (what DDP does, unbucketed)."""

    name = "none"

    def reduce(self, grads: list[torch.Tensor], comm: Comm) -> None:
        flat = _flat(grads)
        comm.all_reduce_mean(flat)
        _unflat(flat, grads)


class _EF:
    """Error-feedback residual over the flattened gradient."""

    def __init__(self, ef: bool):
        self.ef = ef
        self.err: torch.Tensor | None = None

    def add_error(self, flat: torch.Tensor) -> torch.Tensor:
        if self.ef and self.err is not None:
            return flat + self.err
        return flat

    def set_error(self, p: torch.Tensor, sent: torch.Tensor) -> None:
        """``sent``: what this worker's own message decompresses to."""
        if self.ef:
            self.err = p - sent


class TopK(_EF):
    """Keep the k largest-magnitude coordinates of p = g + e (Aji & Heafield 2017; Lin et al.
    2018). Each worker picks different coordinates, so the message is (index, value) pairs
    and aggregation is an all-gather followed by a scatter-add."""

    def __init__(self, ratio: float = 0.01, ef: bool = True):
        super().__init__(ef)
        self.ratio = ratio
        self.name = f"topk{ratio:g}" + ("" if ef else "-noef")

    def reduce(self, grads, comm):
        p = self.add_error(_flat(grads))
        d = p.numel()
        k = max(1, int(d * self.ratio))
        idx = p.abs().topk(k, sorted=False).indices
        vals = p[idx]
        sent = torch.zeros_like(p)
        sent[idx] = vals
        self.set_error(p, sent)
        out = torch.zeros_like(p)
        for i, v in zip(comm.all_gather(idx.int()), comm.all_gather(vals), strict=True):
            out.index_add_(0, i.long(), v)
        _unflat(out / comm.world, grads)


class RandomK(_EF):
    """k coordinates chosen uniformly at random, *the same ones on every worker* (seeded
    by the step), so only values travel and a plain all-reduce aggregates them. With EF
    the values are sent unscaled. Without EF they are scaled by d/k to keep the estimate
    unbiased (Stich et al. 2018)."""

    def __init__(self, ratio: float = 0.01, ef: bool = True, seed: int = 0):
        super().__init__(ef)
        self.ratio = ratio
        self.seed = seed
        self.step = 0
        self.name = f"randomk{ratio:g}" + ("" if ef else "-noef")

    def reduce(self, grads, comm):
        p = self.add_error(_flat(grads))
        d = p.numel()
        k = max(1, int(d * self.ratio))
        g = torch.Generator(device=p.device).manual_seed(self.seed * 1_000_003 + self.step)
        self.step += 1
        # k draws with replacement, deduplicated: no O(d) permutation (300M-entry randperm
        # needs gigabytes); at k/d = 1% about 0.5% of draws collide and are dropped
        idx = torch.randint(0, d, (k,), generator=g, device=p.device).unique()
        k = idx.numel()
        vals = p[idx].clone()
        sent = torch.zeros_like(p)
        sent[idx] = vals
        self.set_error(p, sent)
        comm.all_reduce_mean(vals)
        out = torch.zeros_like(p)
        out[idx] = vals if self.ef else vals * (d / k)
        _unflat(out, grads)


def pack_bits(b: torch.Tensor) -> torch.Tensor:
    """Bool tensor → uint8, 8 flags per byte (little-endian within a byte)."""
    n = b.numel()
    pad = (-n) % 8
    b = torch.cat([b.reshape(-1), b.new_zeros(pad)]).view(-1, 8).to(torch.uint8)
    w = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=b.device)
    return (b * w).sum(1, dtype=torch.uint8)


def unpack_bits(packed: torch.Tensor, n: int) -> torch.Tensor:
    w = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=packed.device)
    return (packed.unsqueeze(1) & w).ne(0).reshape(-1)[:n]


class SignSGD(_EF):
    """EF-signSGD (Karimireddy et al. 2019): send sign(p) as packed bits plus one scale
    ‖p‖₁/d per tensor, so the compressed vector has the same ℓ₁ norm as p. Plain signSGD
    without EF and without the scale is known not to converge in general. ``ef=False``
    keeps the scale and drops the residual."""

    def __init__(self, ef: bool = True):
        super().__init__(ef)
        self.name = "signsgd" + ("" if ef else "-noef")

    def reduce(self, grads, comm):
        p = self.add_error(_flat(grads))
        sizes = [g.numel() for g in grads]
        parts = p.split(sizes)
        scales = torch.stack([q.abs().mean() for q in parts])
        bits = pack_bits(p >= 0)
        sign = unpack_bits(bits, p.numel()).float() * 2 - 1
        rep = torch.repeat_interleave(scales, torch.tensor(sizes, device=p.device))
        self.set_error(p, sign * rep)
        out = torch.zeros_like(p)
        for b, s in zip(comm.all_gather(bits), comm.all_gather(scales), strict=True):
            out += (unpack_bits(b, p.numel()).float() * 2 - 1) * torch.repeat_interleave(
                s, torch.tensor(sizes, device=p.device)
            )
        _unflat(out / comm.world, grads)


class QSGD:
    """QSGD (Alistarh et al. 2017). The flattened gradient is cut into buckets of
    ``bucket`` coordinates. Each coordinate is sent as sign · ℓ / s, where ℓ ∈ {0…s} is
    |v|/‖bucket‖₂ · s *stochastically* rounded, so E[decode] = v exactly. That makes the
    method unbiased, so it needs no error feedback. s = 7 gives levels −7…7, packed as
    4-bit nibbles. s ≤ 127 is sent as int8. One fp32 norm per bucket is also sent."""

    def __init__(self, s: int = 7, bucket: int = 512, seed: int = 0):
        assert 1 <= s <= 127
        self.s, self.bucket = s, bucket
        self.gen = None
        self.seed = seed
        self.name = f"qsgd{s}"

    def encode(self, v: torch.Tensor, rank: int = 0):
        if self.gen is None:
            self.gen = torch.Generator(device=v.device).manual_seed(self.seed * 7919 + rank)
        d = v.numel()
        pad = (-d) % self.bucket
        x = torch.cat([v, v.new_zeros(pad)]).view(-1, self.bucket)
        norms = x.norm(dim=1)
        safe = torch.where(norms > 0, norms, torch.ones_like(norms))
        r = x.abs() / safe[:, None] * self.s
        lvl = (
            r.floor()
            + (torch.rand(r.shape, generator=self.gen, device=r.device) < (r - r.floor())).float()
        )
        q = (lvl * x.sign()).to(torch.int8).reshape(-1)
        if self.s <= 7:  # two signed 4-bit levels per byte
            u = (q + 8).to(torch.uint8).view(-1, 2)
            q = u[:, 0] | (u[:, 1] << 4)
        return q, norms

    def decode(self, q: torch.Tensor, norms: torch.Tensor, d: int) -> torch.Tensor:
        if self.s <= 7:
            lo = (q & 0xF).to(torch.int16) - 8
            hi = (q >> 4).to(torch.int16) - 8
            q = torch.stack([lo, hi], 1).reshape(-1)
        x = q.float().view(-1, self.bucket) * (norms[:, None] / self.s)
        return x.reshape(-1)[:d]

    def reduce(self, grads, comm):
        import torch.distributed as dist

        rank = dist.get_rank() if comm.world > 1 else 0
        v = _flat(grads)
        q, norms = self.encode(v, rank)
        out = torch.zeros_like(v)
        for qq, nn in zip(comm.all_gather(q), comm.all_gather(norms), strict=True):
            out += self.decode(qq, nn, v.numel())
        _unflat(out / comm.world, grads)


class PowerSGD:
    """PowerSGD (Vogels et al. 2019). Each weight matrix's p = g + e (reshaped n×m) is
    approximated at rank r by one step of subspace iteration, warm-started from last
    step's Q:

        P = p Q            all-reduce mean   (the mean of p_i Q is (mean p) Q)
        P = orthonormal(P)
        Q = pᵀ P           all-reduce mean
        update = P Qᵀ,     e = p − P Qᵀ

    Both messages are linear in p, so all-reduce aggregates them, and the update equals
    rank-r subspace iteration on the *mean* gradient. 1-D tensors (biases, norm gains) and
    matrices too small to gain from rank r go uncompressed in one fp32 all-reduce.
    """

    def __init__(self, rank: int = 4, ef: bool = True, seed: int = 0):
        self.r = rank
        self.ef = ef
        self.seed = seed
        self.err: dict[int, torch.Tensor] = {}
        self.Q: dict[int, torch.Tensor] = {}
        self.name = f"powersgd{rank}" + ("" if ef else "-noef")

    def _compressible(self, g: torch.Tensor) -> bool:
        if g.dim() < 2:
            return False
        n, m = g.shape[0], g[0].numel()
        return self.r * (n + m) < n * m

    def reduce(self, grads, comm):
        mats = [i for i, g in enumerate(grads) if self._compressible(g)]
        rest = [i for i, g in enumerate(grads) if not self._compressible(g)]
        if rest:
            flat = _flat([grads[i] for i in rest])
            comm.all_reduce_mean(flat)
            _unflat(flat, [grads[i] for i in rest])
        if not mats:
            return
        M = {}
        for i in mats:
            g = grads[i]
            p = g.reshape(g.shape[0], -1)
            if self.ef and i in self.err:
                p = p + self.err[i]
            M[i] = p
            if i not in self.Q:  # same seed on every worker -> identical initial Q
                gen = torch.Generator().manual_seed(self.seed * 1009 + i)
                self.Q[i] = torch.randn(p.shape[1], self.r, generator=gen).to(p.device)
        Ps = [M[i] @ self.Q[i] for i in mats]
        flat = comm.all_reduce_mean(torch.cat([P.reshape(-1) for P in Ps]))
        off = 0
        for j in range(len(mats)):
            n = Ps[j].numel()
            Ps[j] = torch.linalg.qr(flat[off : off + n].view_as(Ps[j])).Q
            off += n
        Qs = [M[i].T @ Ps[j] for j, i in enumerate(mats)]
        flat = comm.all_reduce_mean(torch.cat([Q.reshape(-1) for Q in Qs]))
        off = 0
        for j, i in enumerate(mats):
            n = Qs[j].numel()
            Q = flat[off : off + n].view_as(Qs[j])
            off += n
            self.Q[i] = Q.clone()
            approx = Ps[j] @ Q.T
            if self.ef:
                self.err[i] = M[i] - approx
            grads[i].copy_(approx.view_as(grads[i]))


def make(name: str, seed: int = 0):
    """Parse a compressor spec: none, powersgd4, topk0.01, randomk0.01, qsgd7, signsgd;
    a ``-noef`` suffix disables error feedback."""
    ef = not name.endswith("-noef")
    base = name.removesuffix("-noef")
    if base == "none":
        return NoCompression()
    if base == "signsgd":
        return SignSGD(ef=ef)
    for prefix, cls in (("powersgd", PowerSGD), ("topk", TopK), ("randomk", RandomK)):
        if base.startswith(prefix):
            arg = base[len(prefix) :]
            if cls is PowerSGD:
                return PowerSGD(rank=int(arg), ef=ef, seed=seed)
            if cls is RandomK:
                return RandomK(ratio=float(arg), ef=ef, seed=seed)
            return TopK(ratio=float(arg), ef=ef)
    if base.startswith("qsgd"):
        return QSGD(s=int(base[4:]), seed=seed)
    raise ValueError(f"unknown compressor {name!r}")


def compression_ratio(payload_bytes: int, n_params: int) -> float:
    """Dense fp32 bytes over bytes actually contributed."""
    return 4 * n_params / max(1, payload_bytes)


__all__ = [
    "NoCompression",
    "PowerSGD",
    "QSGD",
    "RandomK",
    "SignSGD",
    "TopK",
    "compression_ratio",
    "make",
    "pack_bits",
    "unpack_bits",
]
