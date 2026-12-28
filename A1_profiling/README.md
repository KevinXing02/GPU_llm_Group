# A1: Profiling and Optimization

Goal: find where a GPT-2 124M FP32 training step spends its time on a T4, state how much A4 and A5 can gain, and remove
the bottlenecks they do not cover. Baseline: `llm.c-master/train_gpt2_fp32.cu` (never edited).

## Outline

| Step | Question | How | Output | Status |
|---|---|---|---|---|
| S0 Environment | Is the platform fixed and recorded? | commit, GPU, driver, CUDA version | `environment.txt` | done on T4 |
| S1 Baseline | Is the baseline correct, and how fast is it? | compare logits, loss, gradients with PyTorch; median step time after warm-up | `verify.txt`, step time | done on T4 |
| S2 Breakdown | Which operations dominate? Is the GPU ever idle? | CUDA events per operation, Nsight Systems timeline | Fig 1 | done on T4 |
| S3 Limits | How efficient are the GEMMs, and what can A4/A5 gain at most? | TFLOPS per GEMM shape against the T4 peak, Amdahl | Fig 2, Fig 3 | done on T4 |
| S4 Cause | Is each hot kernel limited by compute or by memory? | Nsight Compute: FLOPs and DRAM bytes per kernel, roofline | Fig 4 | done on T4 |
| S4+ Triage | Why: occupancy, coalescing, divergence? Is the GPU idle between kernels? | Nsight Compute speed-of-light, occupancy, sectors per request; launch gaps from the Nsight Systems timeline | triage table, gaps | done on T4 |
| S5 Optimize | Can we speed up what S2 to S4 point to? | one change at a time, each verified as in S1 | `bench.md` (fair), compare table | done: O1 + O2 1.094-1.103x on T4 |
| S6 Re-profile | Did it help, and what is the next bottleneck? | same scripts on the A1, A4 and A5 versions | `A1_Report.ipynb` | A1 done; A4, A5 next |

### Optimizations (S5)

All in `opt/train_gpt2_fp32_a1.cu`, one change at a time; A4 and A5 can start from this file.

| Id | Change | Reason (from the profile) | Laptop test | T4 |
|---|---|---|---|---|
| O1 | forward GEMMs: hand-written kernel to cuBLAS SGEMM + bias kernel | forward GEMM is 29 % of GPU time on T4; hand-written kernel reaches 40-69 % of the roof, cuBLAS 46-89 % on the same shapes | verified; step unchanged | verified; **1470 to 1356 ms, 1.084x** (SM clock locked at 585 MHz, 3 alternating rounds, ranges do not overlap) |
| O2 | attention GEMMs only on the blocks at or below the diagonal (8 row blocks of 128) | the causal mask makes half of every T x T attention matrix zero, yet 6 batched GEMMs per layer computed it in full (17 % of the step) | verified with 4 blocks at T = 64; about 6 % faster than O1 | verified; **O1 1438 to O1+O2 1386 ms** (baseline 1495, 1.079x in total; O1 throttled to 555-570 MHz below the 585 MHz lock, so O2's own share is 1-4 %). Head-size-64 GEMMs at 256-row blocks: 1383 to 1372 ms (128 vs 256 rows), 512 rows slower; **1.044x over O1** |
| Final | O1 + O2, default blocks (128 score rows, 256 head-size-64 rows) | — | — | **baseline 1470.2 / 1477.4 ms, O1 1387.7 / 1420.6 ms, A1 1332.7 / 1350.5 ms: 1.103x / 1.094x** (two runs, 585 MHz lock, 5 rotating rounds; run 2 on a hot GPU) |
| O3 | CUDA Graph for the whole step: decided by measurement | about 1000 launches per step; a graph only removes the idle gaps between kernels | 1.7 % idle | **dropped**: GPU idle 0.5 % (baseline) and 0.4 % (O1+O2), at most 5 ms of a 1000-1200 ms step |

Dropped: AdamW (1.4 % of the step, memory-bound) and FP32 GEMM tuning (cuBLAS reaches 92 % of the FP32 peak
at the 930 MHz the 70 W cap allows).

**Change from the initial plan:** the plan gives A1 only profiling. The topic is "Profiling *and Optimization*", and the
grading asks for optimizations with measured improvement, so S5 adds FP32 optimizations. A1 does not touch FP16 (A4)
or cuBLASLt (A5).

## Run

On Colab, open `A1_Colab.ipynb`, choose a T4 and run all cells. By hand:

```
pip install tiktoken transformers requests
python a1.py setup      # TinyShakespeare + GPT-2 weights + PyTorch reference
python a1.py verify     # must end with "overall okay: 1"
python a1.py profile    # clean timing, then per-operation timing
python a1.py nsys       # timeline, open the .nsys-rep file in Nsight Systems
python a1.py ncu        # Nsight Compute counters for the roofline
python a1.py report     # figures + <tag>_SUMMARY.md
python a1.py compare --tags baseline,a1   # before/after, per category
python a1.py bench --tags baseline,a1     # fair step-time speedup (versions alternate)
```

Results go to `--out` (default `results/`).

## Profile your own version (A4, A5)

```
python a1.py verify  --src path/to/your_train_gpt2.cu --tag a5_fp16
python a1.py profile --src path/to/your_train_gpt2.cu --tag a5_fp16
python a1.py report  --tag a5_fp16
python a1.py compare --tags baseline,a1,a5_fp16
```

`instrument.py` adds the timers to a copy of your file. It finds functions by their baseline names and prints a warning for
each one that is missing. Only `cublasSgemm` and `cublasSgemmStridedBatched` are recognised as GEMMs; wrap other calls
(cuBLASLt, WMMA) yourself inside `{ }` with `PROF_SCOPE("sgemm " + prof_dims(m, n, k), flops);`.

## Measurement rules

- Clean step time and per-operation time come from separate runs; the report states the timing overhead.
- 5 warm-up steps, then the median of 20 steps, on the same batches in the same order.
- SM clock and power are logged, because throttling changes the achievable peak.
- Only T4 results count. Other GPUs are for testing the scripts.
- Run-to-run noise: unchanged code varied by up to 3 ms per category on the laptop, so smaller changes are not claimed.
