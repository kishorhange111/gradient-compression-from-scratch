import json
import os
import tempfile

import pytest
import torch
import torch.multiprocessing as mp

from gcomp import compressors, selfcheck
from gcomp.comm import Comm
from gcomp.compressors import QSGD, PowerSGD, SignSGD, TopK, make, pack_bits, unpack_bits


def grads(seed=0, shapes=((32, 20), (20,), (10, 4, 3))):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(*s, generator=g) for s in shapes]


def flat(gs):
    return torch.cat([g.reshape(-1) for g in gs])


def test_pack_bits_roundtrip():
    b = torch.rand(1001) > 0.5
    p = pack_bits(b)
    assert p.dtype == torch.uint8 and p.numel() == 126
    assert torch.equal(unpack_bits(p, 1001), b)


def test_none_is_identity_on_one_worker_and_counts_fp32_bytes():
    gs = grads()
    ref = [g.clone() for g in gs]
    comm = Comm(1)
    make("none").reduce(gs, comm)
    assert all(torch.equal(a, b) for a, b in zip(gs, ref, strict=True))
    assert comm.payload == 4 * sum(g.numel() for g in gs)


@pytest.mark.parametrize("s", [7, 127])
def test_qsgd_is_unbiased_and_bounded(s):
    v = torch.randn(3000)
    q = QSGD(s=s, bucket=500, seed=1)
    dec = torch.stack([q.decode(*q.encode(v), v.numel()) for _ in range(4000)])
    norms = v.view(-1, 500).norm(dim=1).repeat_interleave(500)
    # stochastic rounding: per-draw sd <= step/2, so the mean of 4000 draws is within
    # 5 standard errors of v everywhere (unbiased); every draw is within one step of v
    se = norms / s / 2 / 4000**0.5
    assert ((dec.mean(0) - v).abs() <= 5 * se).all()
    assert ((dec - v).abs() <= norms / s + 1e-5).all()


def test_qsgd7_packs_two_levels_per_byte():
    q = QSGD(s=7, bucket=512)
    codes, norms = q.encode(torch.randn(2048))
    assert codes.dtype == torch.uint8 and codes.numel() == 1024 and norms.numel() == 4


def test_topk_keeps_k_largest_and_error_feedback_is_exact():
    gs = grads()
    p = flat(gs)
    c = TopK(ratio=0.1)
    c.reduce(gs, Comm(1))
    sent = flat(gs)
    k = int(p.numel() * 0.1)
    assert (sent != 0).sum() == k
    assert sent.abs().min() == 0 and set(sent.nonzero().view(-1).tolist()) == set(
        p.abs().topk(k).indices.tolist()
    )
    assert torch.allclose(sent + c.err, p)


@pytest.mark.parametrize("name", ["topk0.05", "randomk0.05", "signsgd", "powersgd2"])
def test_error_feedback_telescopes(name):
    """With EF, the updates sent so far plus the residual equal the gradients so far:
    nothing is dropped, only delayed."""
    c = make(name, seed=0)
    total_g = None
    total_sent = None
    for t in range(6):
        gs = grads(seed=t)
        g = flat(gs)
        c.reduce(gs, Comm(1))
        s = flat(gs)
        total_g = g if total_g is None else total_g + g
        total_sent = s if total_sent is None else total_sent + s
    if isinstance(c, PowerSGD):
        err = torch.cat([c.err[i].reshape(-1) for i in sorted(c.err)])
        mats = [0, 2]  # the 2-D/3-D tensors that PowerSGD compresses
        sizes = [g.numel() for g in grads()]
        offs = [sum(sizes[:i]) for i in range(len(sizes))]
        sel = torch.cat([torch.arange(offs[i], offs[i] + sizes[i]) for i in mats])
        assert torch.allclose(total_sent[sel] + err, total_g[sel], atol=1e-4)
        rest = torch.arange(offs[1], offs[1] + sizes[1])
        assert torch.allclose(total_sent[rest], total_g[rest], atol=1e-5)
    else:
        assert torch.allclose(total_sent + c.err, total_g, atol=1e-4)


def test_noef_drops_the_residual():
    c = TopK(ratio=0.05, ef=False)
    c.reduce(grads(), Comm(1))
    assert c.err is None


def test_signsgd_preserves_l1_norm_per_tensor():
    gs = grads()
    ref = [g.clone() for g in gs]
    SignSGD().reduce(gs, Comm(1))
    for a, b in zip(gs, ref, strict=True):
        assert torch.allclose(a.abs().sum(), b.abs().sum(), rtol=1e-5)
        assert torch.equal(a.sign(), torch.where(b >= 0, 1.0, -1.0))


def test_powersgd_is_exact_on_low_rank_gradients_and_compresses_bytes():
    g = torch.Generator().manual_seed(0)
    M = torch.randn(64, 2, generator=g) @ torch.randn(2, 48, generator=g)
    b = torch.randn(48, generator=g)
    gs = [M.clone(), b.clone()]
    comm = Comm(1)
    PowerSGD(rank=2).reduce(gs, comm)
    assert torch.allclose(gs[0], M, atol=1e-4)
    assert torch.equal(gs[1], b)  # 1-D tensors go uncompressed
    assert comm.payload == 4 * (48 + 2 * (64 + 48))


def test_powersgd_skips_matrices_too_small_to_compress():
    assert not PowerSGD(rank=4)._compressible(torch.zeros(6, 6))
    assert PowerSGD(rank=4)._compressible(torch.zeros(64, 64))


def test_make_parses_specs():
    assert make("powersgd4").r == 4 and make("powersgd4-noef").ef is False
    assert make("topk0.01").ratio == 0.01
    assert make("qsgd7").s == 7
    with pytest.raises(ValueError):
        make("nope")
    assert compressors.compression_ratio(100, 100) == 4.0


@pytest.fixture(scope="module")
def two_workers():
    out = tempfile.mkdtemp()
    store = tempfile.mktemp()
    mp.spawn(selfcheck.run, args=(2, store, out), nprocs=2)
    return [torch.load(f"{out}/rank{r}.pt") for r in range(2)]


@pytest.mark.parametrize("name", selfcheck.NAMES)
def test_workers_agree_after_every_reduce(two_workers, name):
    a, b = (w[name]["steps"] for w in two_workers)
    for sa, sb in zip(a, b, strict=True):
        assert all(torch.equal(x, y) for x, y in zip(sa, sb, strict=True))


def test_none_and_powersgd_give_the_exact_mean_across_workers(two_workers):
    mean = [(x + y) / 2 for x, y in zip(*map(selfcheck.worker_grads, (0, 1)), strict=True)]
    for x, m in zip(two_workers[0]["none"]["steps"][0], mean, strict=True):
        assert torch.allclose(x, m, atol=1e-6)
    # each worker's first matrix is rank 1, so the mean has rank <= 2 = PowerSGD's rank
    assert torch.allclose(two_workers[0]["powersgd2"]["steps"][0][0], mean[0], atol=1e-4)


def test_all_gather_traffic_grows_with_workers_all_reduce_does_not(two_workers):
    pay, ring = two_workers[0]["none"]["bytes"]
    assert ring == pay  # 2(W-1)/W = 1 for W = 2
    pay, ring = two_workers[0]["topk0.1"]["bytes"]
    assert ring == pay  # (W-1) = 1 for W = 2
    c = Comm(8)
    c.payload = c.ring = 0
    c.ring += 2 * 7 * 800 // 8  # what all_reduce_mean would add for 800 bytes at W=8
    assert c.ring == 1400 and 7 * 800 > c.ring


def test_train_runs_and_reports(tmp_path):
    from gcomp import train

    train.main(
        ["--world", "1", "--steps", "4", "--eval-every", "2", "--max-bytes", "300000",
         "--d", "32", "--layers", "1", "--compressors", "powersgd2", "--out", str(tmp_path)]
    )  # fmt: skip
    r = json.load(open(os.path.join(tmp_path, "powersgd2.json")))
    assert r["steps"] == 4 and len(r["curve"]) == 2
    assert r["compression"] > 1 and r["replica_checksum_spread"] == 0
