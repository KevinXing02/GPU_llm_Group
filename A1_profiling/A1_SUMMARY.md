# A1 Profiling and Optimization: summary

GPT-2 124M, FP32 training with llm.c on an NVIDIA T4, B = 4, T = 1024. Baseline: `train_gpt2_fp32.cu`. Final A1
version: `opt/train_gpt2_fp32_a1.cu`. Both match the PyTorch reference (logits, loss, all gradients, 10 steps).

## Result

| Version | Change | Speedup | How it was measured |
|---|---|---|---|
| O1 | forward GEMMs: hand-written kernel replaced by cuBLAS | 1.040x to 1.084x | two Colab sessions |
| O2 | attention GEMMs skip the masked blocks | 1.044x over O1 | |
| **O1 + O2** | | **about 1.09x** | product of the two |
| O3 | CUDA Graph | dropped | at most 0.5 % to gain |

- The O1 range comes from two sessions: in the 1.040x one, the O1 rounds ran at 555 to 570 MHz instead of 585 MHz.
- All step times come from the same fair bench. The SM clock was locked at 585 MHz, the versions ran alternately, and
  each value is the median of 3 rounds of 20 steps.
- The lock is needed because the 70 W power cap lets a hot T4 clock lower. Versions measured one after the other
  differed by up to 25 % for that reason alone.

## 1. Where the time goes (L1, L2: Amdahl, NVTX + Nsight Systems)

![breakdown](figures/fig1_breakdown.png)

- GEMMs take 90 % of the step. Softmax, LayerNorm, GELU and AdamW together take less than 8 %.
- The power cap holds the SM clock at 840 to 930 MHz, not the 1590 MHz boost. The reachable FP32 peak is therefore
  4.3 to 4.8 TFLOPS, not 8.1. The best cuBLAS GEMM reaches 93 % of it.
- **Handover to A4 and A5:**
  - After A1, GEMMs take 91 % of the step.
  - GEMMs 8x faster (the FP16 Tensor Core to FP32 peak ratio) give a step at most 4.9x faster.
  - Infinitely fast GEMMs give at most 11.1x.

## 2. Why the kernels are as fast as they are (L3, L6: roofline, Nsight Compute triage)

Every one of the 10 longest kernels, in both versions, is **compute-bound**:

| Measure | Value | Conclusion |
|---|---|---|
| SM throughput | 87 to 97 % of peak (69 to 75 % for the hand-written forward GEMM) | the FP32 units are the limit |
| DRAM throughput | 18 to 45 % of peak | not memory-bound |
| Sectors per load request | 4 (`float`), 16 (`float4`) | fully coalesced |
| Active threads per warp | 32 | no divergence |
| Occupancy | 50 %, set by about 122 registers per thread | cuBLAS's own choice, a known trade-off for register tiling |

- FP32 has little headroom left. The remaining lever is lower precision on Tensor Cores (A4, A5).
- The non-GEMM kernels (softmax, GELU, LayerNorm, AdamW) are DRAM-bound at 245 to 280 GB/s, i.e. 77 to 88 % of the
  320 GB/s peak. Making them faster means moving fewer bytes, for example by fusing kernels, which only pays for 8 %
  of the step.

## 3. Optimizations

**O1: use the library for GEMMs (L7).**
- The forward GEMM was a hand-written shared-memory tiling kernel. It reached 39 to 69 % of the roofline, while cuBLAS
  reached 46 to 89 % on the same shapes.
- It is replaced by `cublasSgemm` plus a `float4` bias kernel.

**O2: skip computation on known zeros (L5, structured sparsity).**
- The causal mask makes the upper half of every T x T attention matrix zero, yet 6 batched GEMMs per layer computed it.
- O2 cuts T into row blocks and runs only the blocks on or below the diagonal. That is 56 % of the work with 128-row
  blocks and 62 % with 256-row blocks.
- The masked part of `att` and `dpreatt` is always zero, so the result is exact.

![attention](figures/fig2_attention.png)

- The GEMMs that produce the T x T scores, and those that reduce over a full row, sped up 23 to 34 %.
- The two transposed backward GEMMs gained only 7 %.
- Each block of these GEMMs is only 64 wide (the head size), so a launch has too few thread blocks to fill the 40 SMs.
  This is the L6 occupancy and load-balance trade-off: smaller blocks skip more zeros but use the GPU less well.

![block sweep](figures/fig3_block_sweep.png)

- The sweep confirms the trade-off. For the head-size-64 GEMMs, 256-row blocks were fastest in every round.
- The final version uses 128-row blocks for the score GEMMs and 256-row blocks for the head-size-64 GEMMs.

**O3: CUDA Graph (L6), decided by measurement, not built.**
- A step launches 441 kernels in the baseline and about 1000 with O2.
- The Nsight Systems timeline shows the GPU idle only 0.5 % and 0.4 % of the step. The median gap between kernels is
  1.2 to 1.3 us.
- A graph removes only launch gaps, so it could save at most 5 ms of a 1000 to 1400 ms step.

## Dropped, with the reason

| Candidate | Reason |
|---|---|
| Tuning FP32 GEMMs further | cuBLAS reaches 93 % of the peak the clock allows, and the SM units are 87 to 97 % busy |
| AdamW and other element-wise kernels | 1.3 % of the step each; already at 77 to 88 % of DRAM bandwidth |
| CUDA Graph | at most 0.5 % to gain (see O3) |

## Change from the initial plan

The plan gave A1 profiling only. The topic is "Profiling and Optimization", so A1 adds the FP32 optimizations O1 and
O2. A1 does not touch FP16 (A4) or Tensor Cores (A5).
