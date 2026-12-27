# Pilot results — geometric/geometry-flavored arms vs control

1B-token pilot (2026-12-26/27), prompted by @cirnosad's architecture threads:
do the exotic components earn their keep over a vanilla GPT-2-atop-JAX control?

## Setup

- Model: 12 layers, `H=12`, `E=768`, `V=50304`, `L=1024` — **152.7M params**
  (SwiGLU `4*e` expansion), RoPE, RMSNorm, native JAX `dot_product_attention`
  with cuDNN FlashAttention in BF16 (FP32 master weights + optimizer).
- Data: FineWeb-Edu, 1.2B tokens prepped as mmap'd `uint16` shards
  (`fineweb.py --n-shards`); 32×16×1024 tokens per macro-step (524,288 tok),
  fused `lax.scan` grad accumulation, AdamW (clip 1.0, wd 0.1, cosine + warmup).
- Budget: 1,907 macro-steps = **1.0B tokens/arm**; evals every 250 steps
  (val loss + full 10,042-example HellaSwag); post probes (per-tensor
  INT8/INT4 fake-quant PPL, L=2048/4096 length extrapolation, synthetic
  passkey retrieval).
- Hardware: `archllm` GPU 1 (RTX PRO 6000 Blackwell, 96 GB), runner
  `run_pilot.py`, arm definitions `pilot_arms.py`.

## Arms

| Arm | Change vs control |
|---|---|
| A | Control: AdamW, RMSNorm + residual |
| B | A + Muon (NS5 spectral updates on block matrices; `--muon-scale` tested at 1.0 and 0.125) |
| C | A + S²-LLG trunk: unit-spinor states (256×3), Möbius boost + Gilbert damping per sublayer, untied cosine head |
| D | A + Loxo-Rel attention: log-time loxodromic relative scores, per-head log-spaced α, query-tile chunked `lax.scan` |

## Leaderboard (final, 1B tokens)

| Arm | Val loss | HellaSwag | INT8 PPL | INT4 PPL | L2048 loss | L4096 loss | Steady tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A Control** | **3.479** | 0.2599 | **32.44** | 38.85 | 3.779 | 4.524 | **154.7k** |
| B +Muon (1.0×) | 11.124 | 0.2578 | 67,716 | 59,244 | 11.11 | 11.08 | 154.9k |
| B +Muon (⅛×, partial → 900) | 11.51 @900 | — | — | — | — | — | ~153k |
| C +S²-LLG | 4.735 | 0.2417 | 113.9 | 157.2 | 4.774 | 4.936 | 132.7k |
| **D +Loxo-Rel** | 3.487 | **0.2605** | 32.70 | **38.35** | **3.467** | **3.642** | 55.3k |

Passkey retrieval: 0/4 all arms (induction heads don't form below ~1B
tokens — not discriminating at this budget).

## Findings

1. **D ties A in-distribution (Δ0.008, noise) and wins past training
   length.** RoPE control decays +0.30 nats at L2048 / +1.05 at L4096;
   Loxo-Rel loses only −0.02 / +0.15 (L2048 even beats its own in-length
   val). D also has the best INT4 PPL. Cost: 2.8× step time (pure-JAX
   chunked attention; a Pallas kernel was the planned fallback).
2. **Muon loses at this scale at both ends of its lr spectrum.** Branch-RMS
   measurement: at scale 1.0 the Muon branch moved 0.91×lr/entry (≈1.8×
   AdamW's 0.50×lr) → loss spiked 11.7→13.5 in 100 steps, never recovered
   (11.12 final). At ⅛ scale (0.114×lr) there's no spike but the trunk
   learns ~4× slower (12.14→11.51 over 900 steps vs A's 6.05@100). Muon's
   wins in the literature live at larger models / longer runs.
3. **S²-LLG trunk: real learning, capacity-limited.** Steady descent
   (11.68→4.73) at only +15% step time, but 1.26 nats behind control and
   the worst quantization (INT8 113.9) — the 256-spinor (768→256×3)
   bottleneck costs capacity. Also needed a manifold reprojection fix
   (Möbius formula assumes unit-spinor input; bf16 rounding compounded
   ~1.5%/step into a norm blowup).
4. **Harness wins that stay regardless:** BF16 + cuDNN FA (2.6× over the
   original FP32 path), fused `lax.scan` macro-step, and batched/bucketed
   HellaSwag (12.3 h → 8.9 s per full eval).

## Verdict

Not compelling enough to justify the 10B follow-up: no arm beat the control
on in-distribution loss, and the one real edge (D's length extrapolation)
costs 2.8× throughput at this implementation maturity. If a 10B run ever
happens: A for throughput, D if long context matters.

## Artifacts

- `archllm:~/gpt2jax-bench/`: `pilot_summary.json` (all arms incl. `B_ms8`
  partial), `pilot_{A,B,C,D}.jsonl` + `pilot_B_ms8.jsonl` trajectories,
  `pilot_{A,B,C,D}_params.pkl` checkpoints (~1.8 GB each), `pilot_run.log`,
  `pilot_B_ms8.log`.
- `pilot_summary.json` committed here (machine-readable trajectories).
- Code history: RoPE/PRNG/norm-dispatch fixes → BF16/`lax.scan`/bucketed
  HellaSwag (`8222438`) → pilot harness (`fe536a7`) → `--muon-scale`/`--tag`
  (`c77b15d`).
