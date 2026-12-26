# A1: Profiling and Optimization

Goal: find where a GPT-2 124M FP32 training step spends its time on a T4, state how much A4 and A5 can gain, and remove
the bottlenecks they do not cover. Baseline: `llm.c-master/train_gpt2_fp32.cu` (never edited).

## Outline

| Step | Question | How | Output | Status |
|---|---|---|---|---|
| S0 Environment | Is the platform fixed and recorded? | commit, GPU, driver, CUDA version | `environment.txt` | ready to run |
| S1 Baseline | Is the baseline correct, and how fast is it? | compare logits, loss, gradients with PyTorch; median step time after warm-up | `verify.txt`, step time | ready to run |
| S2 Breakdown | Which operations dominate? Is the GPU ever idle? | CUDA events per operation, Nsight Systems timeline | Fig 1 | ready to run |
| S3 Limits | How efficient are the GEMMs, and what can A4/A5 gain at most? | TFLOPS per GEMM shape against the T4 peak, Amdahl | Fig 2, Fig 3 | ready to run |
| S4 Cause | Is each hot kernel limited by compute or by memory? | Nsight Compute if Colab allows its counters; otherwise measured time with counted FLOPs and bytes. Roofline | Fig 4 | after S2 |
| S5 Optimize | Can we speed up what S2 to S4 point to? | one change at a time, each verified as in S1 | speedup per change | after S4 |
| S6 Re-profile | Did it help, and what is the next bottleneck? | same scripts on the A1, A4 and A5 versions | before/after figure | after S5 |

Candidates for S5, to be confirmed or dropped by the measurements:

- the hand-written forward matmul kernel, against cuBLAS
- AdamW, which reads and writes four full-size parameter arrays
- the embedding backward and LayerNorm backward, which use atomics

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
python a1.py report     # figures + <tag>_SUMMARY.md
```

Results go to `--out` (default `results/`).

## Profile your own version (A4, A5)

```
python a1.py profile --src path/to/your_train_gpt2.cu --tag a5_fp16
python a1.py report --tag a5_fp16
```

`instrument.py` adds the timers to a copy of your file. It finds functions by their baseline names and prints a warning for
each one that is missing. Only `cublasSgemm` and `cublasSgemmStridedBatched` are recognised as GEMMs; wrap other calls
(cuBLASLt, WMMA) yourself inside `{ }` with `PROF_SCOPE("sgemm " + prof_dims(m, n, k), flops);`.

## Measurement rules

- Clean step time and per-operation time come from separate runs; the report states the timing overhead.
- 5 warm-up steps, then the median of 20 steps, on the same batches in the same order.
- SM clock and power are logged, because throttling changes the achievable peak.
- Only T4 results count. Other GPUs are for testing the scripts.
