# A1 handover: start here

For A4 (reduced precision) and A5 (Tensor Cores). This page covers what to read, in which order, and what can break
silently.

## Where things stand

- A1 made FP32 training **1.094–1.103× faster** (two runs of the clock-locked bench, final code).
- GEMMs are still **92%** of the step, and all of them are compute-bound.
- FP32 has little left to gain. FP16 Tensor Cores are the next lever: **up to 5.0×** if the GEMMs become 8× faster.

## Read in this order (about 20 minutes)

| # | What | Why | Time |
|---|---|---|---|
| 1 | [A1_Report.ipynb](A1_Report.ipynb) §1, *Executive summary*, and Fig. 7 (§3.4) | results table, measurement method, bench spread | 3 min |
| 2 | §4, *Status and handover* | what is done, what is open, concrete next steps for you | 5 min |
| 3 | §2 and Fig. 1, Fig. 6 | where the time goes; why GEMMs are the target | 5 min |
| 4 | §3.2, O2 (Fig. 2, Fig. 3) | you will change the attention GEMMs it introduced | 5 min |
| 5 | [opt/train_gpt2_fp32_a1.cu](opt/train_gpt2_fp32_a1.cu): `matmul_forward` and `causal_gemm` | the code you will modify | — |
| 6 | [README.md](README.md), section *Run* | how to verify, profile and bench a version | when you first run |

You can skip §3.1 (O1) and §3.3 (O3) unless you need the details.

## Pay attention to

1. **Start from the A1 file, not the baseline.**
   - Copy `opt/train_gpt2_fp32_a1.cu`. The llm.c baseline `train_gpt2_fp32.cu` stays unedited as the reference.
   - All A1 changes are inside the copy: O1 is in `matmul_forward`, O2 is `causal_gemm`.
2. **O2 relies on zeros above the diagonal.**
   - The softmax kernels write only the lower triangle. `causal_gemm` therefore needs the upper triangle of `att` and
     `dpreatt` to be exactly 0.
   - `dpreatt` sits in the gradient buffer, which `cudaMemset` clears every step: safe.
   - `att` sits in the activation buffer. `cudaMalloc` does not promise zeroed memory, so the A1 version clears this
     buffer once after allocating it (`malloc_and_point`).
   - If you allocate, reuse or repack these buffers differently (for example in FP16), keep that clearing for the new
     `att` buffer. Otherwise the results can be **silently wrong**. Re-run the PyTorch check either way.
3. **Switching O2 off and tuning it.**
   - `-DATT_BLOCK=0` gives O1 only.
   - `ATT_BLOCK` (default 128) sets the block size for the score GEMMs.
   - `ATT_BLOCK_PV` (default 256) sets it for the head-size-64 GEMMs.
   - With Tensor Cores the best block size may move (Fig. 3); re-check it.
4. **The profiler sees only wrapped calls.**
   - [prof.h](prof.h) redirects `cublasSgemm` and `cublasSgemmStridedBatched` to timed wrappers.
   - New calls such as `cublasGemmEx` or `cublasGemmStridedBatchedEx` are **not** wrapped. They still run, but their
     time is reported under the surrounding operation, not as GEMM.
   - Add matching wrappers in `prof.h` before you profile.
5. **Compare speed only with the fair bench.**
   - A hot T4 lowers its clock under the 70 W power cap, so runs differ by up to 25%.
   - Use `a1.py bench`: SM clock locked at 585 MHz, versions alternating with rotating start order, median of rounds.
   - Even with the lock, a hot GPU (about 80 °C) slows and scatters the steps (Fig. 7b). Run each comparison at least
     twice.
   - Put your version and the A1 version in the same bench call.
   - Profile times (Nsight, CUDA events) are for shares and causes, not for speedups.
6. **Check correctness before speed.**
   - Every A1 variant matches PyTorch (logits, loss, all gradients, 10 steps).
   - FP16 will not match exactly. Decide and state your tolerance up front.
7. **Shapes are Tensor Core friendly.** Every GEMM dimension (64, 768, 1024, 2304, 3072, 50304) is a multiple of 8, so
   no padding is needed.

## Files

| File | Purpose |
|---|---|
| `A1_Report.ipynb`, `figures/` | the A1 report |
| `opt/train_gpt2_fp32_a1.cu` | A1 training code (O1 + O2), the starting point for A4/A5 |
| `prof.h`, `profile_main.cu`, `instrument.py` | profiling layer (NVTX, CUDA events, cuBLAS wrappers) |
| `a1.py` | build, verify, profile and bench driver |
| `report.py`, `compare.py`, `report_common.py` | report figures, roofline, triage, launch gaps |
| `A1_Colab.ipynb` | the Colab notebook that ran everything on the T4 |
| `README.md` | A1 outline, optimization log and run commands |

Results from the T4 runs (CSV, Nsight files, figures) are in the shared Google Drive results folder, one file prefix
per version (`baseline_`, `a1_`, `bench_`).
