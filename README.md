# gradient-compression-from-scratch

[![CI](https://github.com/kishorhange111/gradient-compression-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/kishorhange111/gradient-compression-from-scratch/actions/workflows/ci.yml)

Communication-efficient data parallelism, built from scratch on real `torch.distributed` collectives. Five gradient compressors are implemented directly from their papers, each with an error-feedback switch:

| compressor | paper | message | aggregated by |
|---|---|---|---|
| **PowerSGD** rank r | Vogels et al. 2019 | P (n×r), Q (m×r) per weight matrix, warm-started | all-reduce (linear) |
| **Random-k** | Stich et al. 2018 | k values at indices drawn from a shared seed | all-reduce (linear) |
| **Top-k** | Aji & Heafield 2017; Lin et al. 2018 | k (int32 index, fp32 value) pairs | all-gather |
| **QSGD** s levels | Alistarh et al. 2017 | stochastically rounded levels, 4-bit packed for s ≤ 7, plus one norm per 512-bucket | all-gather |
| **EF-signSGD** | Karimireddy et al. 2019 | packed sign bits plus one ℓ₁ scale per tensor | all-gather |

`Comm` is the only route between workers, so every byte is counted. It counts each worker's *payload* (its message size) and its *ring traffic* (what it sends under ring all-reduce, 2(W−1)/W·n, or ring all-gather, (W−1)·n).

## The point most write-ups skip: linearity

PowerSGD and shared-seed Random-k are **linear** in the gradient. The mean of the workers' messages equals the message of the mean gradient, so a normal all-reduce aggregates them. Their traffic stays below 2× the message size however many workers join.

Top-k (each worker picks different coordinates), QSGD (per-worker norms and random rounding) and sign compression (sign of a sum ≠ sum of signs) are not linear. They need an **all-gather**, and each worker then sends (W−1) messages, so traffic grows linearly in W. At 4 workers sign compression cuts traffic 16×. At 64 workers it sends as much as uncompressed fp32 all-reduce, and QSGD sends 4× *more*. That is why PowerSGD is the scheme that ships in PyTorch DDP as a comm hook.

## Error feedback

A biased compressor C drops part of the gradient. Error feedback keeps the dropped part in a residual and adds it back next step: p = g + e, send C(p), set e ← p − C(p). The tests check the telescoping identity directly: the sum of the updates sent so far plus the current residual equals the sum of the gradients so far, so nothing is lost, only delayed.

## Experiment

The model is a 0.88M-parameter byte-level GPT (4 layers, d = 128, context 128). The text is the CPython 3.13 standard library source, 10.3 MB train and 0.45 MB validation, split by file; it needs no download. Training uses **4 worker processes** joined by gloo, 16 sequences per worker per step (8,192 tokens), 800 steps, AdamW (lr 3e-3, 100-step warmup, cosine), and gradient clipping at 1.0 after aggregation. Every run is the same seed with the same data order; only the compressor changes.

```
python -m gcomp.train --world 4 --steps 800 --out results/gpt-stdlib-w4 \
    --compressors none powersgd4 powersgd1 topk0.01 randomk0.01 qsgd7 signsgd \
                  powersgd4-noef topk0.01-noef signsgd-noef
python -m gcomp.report results/gpt-stdlib-w4
```

## Results

The table shows validation loss (nats per byte) after 800 steps and bytes per worker per step. The W = 4 ring column is measured. The W = 64 column projects the measured message size with the ring formulas (see `gcomp.report`). After every run, all four replicas had **bit-identical parameters**.

| compressor | val loss | Δ vs none | payload KB | compression | ring KB, W=4 | ring KB, W=64 | replicas equal |
|---|---|---|---|---|---|---|---|
| none | 1.250 | +0.000 | 3501 | 1.0× | 5252 | 6893 | yes |
| signsgd-noef | 1.357 | +0.107 | 110 | 31.9× | 329 | 6906 | yes |
| qsgd7 | 1.398 | +0.149 | 445 | 7.9× | 1334 | 28010 | yes |
| powersgd4 | 1.536 | +0.286 | 175 | 20.0× | 263 | 345 | yes |
| topk0.01 | 1.922 | +0.672 | 70 | 50.0× | 210 | 4411 | yes |
| powersgd4-noef | 1.977 | +0.727 | 175 | 20.0× | 263 | 345 | yes |
| signsgd | 2.054 | +0.804 | 110 | 31.9× | 329 | 6906 | yes |
| powersgd1 | 2.076 | +0.826 | 65 | 54.3× | 97 | 127 | yes |
| topk0.01-noef | 2.241 | +0.992 | 70 | 50.0× | 210 | 4411 | yes |
| randomk0.01 | 2.586 | +1.336 | 35 | 100.0× | 53 | 69 | yes |

Validation loss over training (every 100 steps):

| compressor | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 |
|---|---|---|---|---|---|---|---|---|
| none | 2.31 | 1.97 | 1.68 | 1.52 | 1.41 | 1.33 | 1.28 | 1.25 |
| signsgd-noef | 2.36 | 2.04 | 1.76 | 1.63 | 1.52 | 1.43 | 1.39 | 1.36 |
| qsgd7 | 2.35 | 2.06 | 1.80 | 1.66 | 1.55 | 1.47 | 1.43 | 1.40 |
| powersgd4 | 2.42 | 2.20 | 2.03 | 1.88 | 1.75 | 1.64 | 1.57 | 1.54 |
| topk0.01 | 2.85 | 2.40 | 2.32 | 2.20 | 2.12 | 2.04 | 1.98 | 1.92 |
| powersgd4-noef | 2.56 | 2.31 | 2.22 | 2.16 | 2.10 | 2.03 | 2.00 | 1.98 |
| signsgd | 2.76 | 2.54 | 2.38 | 2.29 | 2.24 | 2.17 | 2.10 | 2.05 |
| powersgd1 | 2.67 | 2.52 | 2.40 | 2.33 | 2.21 | 2.14 | 2.11 | 2.08 |
| topk0.01-noef | 2.63 | 2.43 | 2.35 | 2.31 | 2.28 | 2.27 | 2.25 | 2.24 |
| randomk0.01 | 3.80 | 3.41 | 3.09 | 2.97 | 2.79 | 2.68 | 2.62 | 2.59 |

**What the measurements show**

- **Quality per byte.** QSGD (8× compression) loses the least (+0.15 nats). PowerSGD rank 4 (20×) costs +0.29, Top-k 1% (50×) costs +0.67, and Random-k 1% (100×) is far behind at +1.34. Random-k with error feedback learns, but every coordinate is updated only once per ~100 steps on average.
- **Error feedback is what makes biased compressors work.** Removing it raises PowerSGD-4 from 1.54 to 1.98 and Top-k from 1.92 to 2.24. Top-k without EF barely moves after step 500 (2.28 → 2.24).
- **Except for sign, under both optimizers.** Scaled sign compression *without* EF (1.36) beats EF-signSGD (2.05) by a wide margin. I first guessed this was specific to Adam, whose per-coordinate normalisation is close to sign descent already. The momentum-SGD re-run below rules that out.
- **Scaling with workers decides the winner.** In bytes at W = 4, sign without EF looks best: 16× less traffic for +0.11 nats. At W = 64 its all-gather traffic equals uncompressed all-reduce. QSGD's is 4× worse than uncompressed. PowerSGD-4 stays at 345 KB against 6.9 MB, 20× less at any W.
- **PowerSGD rank matters.** Rank 1 sends 63% fewer bytes than rank 4 but costs another +0.54 nats on this model.

**Re-run with momentum SGD** (Nesterov 0.9, the optimizer of the PowerSGD and EF-signSGD papers). The learning rate was 1.0, the best of {0.1, 0.3, 1.0} for the uncompressed baseline in a 150-step probe. Raw results are in `results/gpt-stdlib-w4-sgd*`.

| compressor | val loss, 800 steps |
|---|---|
| none | 1.279 |
| signsgd-noef | 1.384 |
| powersgd4 | 1.507 |
| signsgd (EF), lr 1.0 | **diverges** (3.8 → 11.5, oscillating from step 100) |
| signsgd (EF), lr 0.3 | 2.157 (unstable: 2.17 at step 400, 2.60 at 500) |
| signsgd (EF), lr 0.1 | 2.191 |

Sign without EF behaves the same under SGD as under AdamW. EF-signSGD is the outlier under both, so the Adam-specific explanation is wrong. The likelier cause, *not isolated here*, is the order of operations. Error feedback is applied to the raw gradient and momentum is applied afterwards. Karimireddy et al. analyse EF on the update with no momentum, and the per-tensor scale ‖p‖₁/d grows with the accumulated residual. PowerSGD with EF is stable in the same arrangement (1.507), so the problem is specific to sign. Testing "EF after momentum" is the next experiment.

## What compression costs in compute (GPU)

Compression is not free. Encoding runs on the critical path between backward and the optimizer step, so a compressor pays only while the transfer time it saves exceeds its compute time. `python -m gcomp.bench_gpu` times one full `reduce` call with no network: flatten, error feedback, encode and decode. The gradients are shaped like 4 transformer blocks at d = 2048 (201M parameters). It then computes the **break-even bandwidth** for 8 workers on a ring, B* = (dense ring bytes − compressed ring bytes) / compute time. On links faster than B*, plain fp32 all-reduce wins. Measured on a **Tesla T4** (`results/gpu-cost-t4.json`; median of 5):

| compressor | compute per step | ring MB at W = 8 | break-even link |
|---|---|---|---|
| none (flatten only) | 13.5 ms | 1409 | — |
| powersgd1 | 38.2 ms | 0.9 | 295 Gbit/s |
| powersgd4 | 41.3 ms | 3.7 | 272 Gbit/s |
| randomk0.01 | 48.0 ms | 14.0 | 233 Gbit/s |
| topk0.01 | 82.7 ms | 112.7 | 125 Gbit/s |
| signsgd | 240.5 ms | 176.2 | 41 Gbit/s |
| qsgd7 | 173.3 ms | 715.7 | 32 Gbit/s |

- **PowerSGD is the cheapest to compute *and* the smallest on the wire.** Its work is two thin matmuls and a QR per layer, which GPUs do well. It pays on any link slower than about 270 Gbit/s: every Ethernet or InfiniBand link between nodes. Inside an NVLink node it doesn't pay; NVLink is several Tbit/s.
- **Selection and bit-twiddling are expensive.** Top-k's selection over 201M values costs 2× PowerSGD's compute. Sign packing and QSGD's stochastic rounding, written as plain PyTorch elementwise ops, cost 4–6×. That pushes their break-even down to 32–41 Gbit/s, below the 100–400 Gbit/s links of a modern cluster.
- These are straightforward PyTorch implementations on a T4. Fused kernels or a faster GPU would cut compute time and raise every break-even point. The *ordering* reflects the operations themselves: matmuls are cheap and selection or packing is not.

**Limits.** Each configuration ran once with one seed, at 800 steps on a 0.88M-parameter model, so these are short-horizon results. The gaps might shrink with longer training, as the PowerSGD paper reports at scale. All runs use AdamW with one shared learning rate, untuned per compressor. Communication *time* measured on one machine over loopback is not representative of a network, so the comparison is in bytes. The `comm_ms_per_step` field in each JSON is kept only for completeness.

## Tests

`pytest -q` runs 25 CPU tests, including two-process gloo tests. They check:
- every compressor leaves **all workers with identical tensors** after every reduce;
- uncompressed and PowerSGD reduces give the **exact mean** across workers (PowerSGD on per-worker rank-1 gradients at rank 2);
- **QSGD is unbiased**: the mean of 4,000 decodes is within 5 standard errors of v, and every decode is within one grid step;
- 4-bit packing of QSGD levels and sign-bit packing round-trip, with the expected byte counts;
- Top-k keeps exactly the k largest coordinates, and its residual is exact;
- **error feedback telescopes** for Top-k, Random-k, sign and PowerSGD;
- PowerSGD is exact on low-rank gradients, passes 1-D tensors through uncompressed, and counts 4·r·(n+m) bytes;
- scaled sign preserves each tensor's ℓ₁ norm;
- ring-traffic accounting for all-reduce vs all-gather, and an end-to-end training smoke run.

```
pip install -e ".[dev]" && pytest -q
```
