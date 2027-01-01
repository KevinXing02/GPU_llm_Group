# A4: Reduced precision

FP16 GEMM inputs with FP32 accumulation, FP32 master weights, dynamic loss scaling, and casts fused into the softmax
kernels. Starts from `A1_profiling/opt/train_gpt2_fp32_a1.cu`.

| File | Purpose |
|---|---|
| `train_gpt2_a4.cu` | training code |
| `test_a4.cu`, `a4.py` | errors against the PyTorch reference |
| `tc_check.py` | which kernels use the FP16 tensor pipe |
| `A4_Colab.ipynb` | runs everything on a T4 |
| `A4_Report.ipynb`, `report_a4.py`, `figures/` | report and its figures |
| `results/` | measured results, written by the notebook |
| `a4_cast_events_ops.csv`, `memory_from_bench_log.txt` | report inputs from an earlier session |

Switches (`-D`): `A4_FP16=0` (FP32), `A4_FUSE=0` (separate casts), `A4_STATS=1` (overflow / underflow counts),
`LOSS_SCALE_INIT`.
