"""Do the FP16 GEMMs run on Tensor Cores? Nsight Compute on one small training step.

  python tc_check.py --out DIR

Only three counters and T=256: ncu replays every kernel and has to save and restore device memory, which is very slow
at T=1024 (about 10 GB). The result says which pipe each kernel uses; it is not a performance measurement.
"""
import argparse
import csv
import glob
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "A1_profiling"))
import a1  # noqa: E402

TENSOR = "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active"  # FP16 tensor pipe
METRICS = ["gpu__time_duration.sum", TENSOR]

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--out", type=Path, default=HERE / "results")
p.add_argument("-t", type=int, default=256)
args = p.parse_args()
args.out = args.out.resolve()
args.out.mkdir(parents=True, exist_ok=True)

exe = a1.build_profiler(argparse.Namespace(tag="a4_tc", src=HERE / "train_gpt2_a4.cu"))
tool = shutil.which("ncu") or next(iter(sorted(glob.glob("/usr/local/cuda*/bin/ncu"))), None)
if not tool:
    sys.exit("ncu not found")
text = a1.run([tool, "--clock-control", "none", "--nvtx", "--nvtx-include", "last_step/", "--metrics", ",".join(METRICS),
               "--csv", "--page", "raw", exe, "-b", 4, "-t", args.t, "-n", 1, "-w", 1, "-p", 0, "-o", a1.BUILD / "tc_run"],
              cwd=a1.LLM, log=args.out / "tc_ncu_log.txt")
if "ERR_NVGPUCTRPERM" in text:
    sys.exit("ncu has no permission for GPU performance counters on this machine")
lines = [l for l in text.splitlines() if l.startswith('"')]
(args.out / "a4_tc_ncu.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")

kernels = {}  # name -> [launches, total ms, max tensor %]
rows = list(csv.DictReader(lines))
unit = {"ns": 1e-6, "nsecond": 1e-6, "us": 1e-3, "usecond": 1e-3, "ms": 1.0, "msecond": 1.0}[rows[0][METRICS[0]]]
for r in rows[1:]:  # the first row holds the units
    k = kernels.setdefault(r["Kernel Name"].split("(")[0][:70], [0, 0.0, 0.0])
    k[0] += 1
    k[1] += float(r[METRICS[0]].replace(",", "")) * unit
    k[2] = max(k[2], float(r[TENSOR].replace(",", "")))

total = sum(k[1] for k in kernels.values())
tensor = sum(k[1] for k in kernels.values() if k[2] > 0)
report = [f"{'kernel':70s} launches      ms  max FP16 tensor pipe %"]
for name, (n, ms, pct) in sorted(kernels.items(), key=lambda kv: -kv[1][1]):
    report.append(f"{name:70s} {n:8d} {ms:7.2f}  {pct:6.1f}")
report.append(f"\nkernels that use the FP16 tensor pipe: {tensor:.1f} of {total:.1f} ms kernel time "
              f"({100 * tensor / total:.0f} %), T={args.t}")
(args.out / "a4_tensor_core.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
print("\n".join(report))
