"""Accuracy check of the A4 version against the PyTorch reference (run A1's `a1.py setup` first).

  python a4.py                          FP16 GEMMs
  python a4.py --define A4_FP16=0       same code in FP32, the control
  python a4.py --define A4_STATS=1      also count FP16 gradient overflow / underflow
  python a4.py --define A4_FUSE=0       separate cast kernels, as before fusion (should give the same numbers)
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "A1_profiling"))
import a1  # noqa: E402  (reuses A1's compiler flags and runner)

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--define", default="", help="comma-separated -D macros")
p.add_argument("--out", type=Path, default=HERE / "results")
args = p.parse_args()
args.out = args.out.resolve()
args.out.mkdir(parents=True, exist_ok=True)
a1.DEFINES.extend(d for d in args.define.split(",") if d)
a1.BUILD.mkdir(exist_ok=True)
exe = a1.BUILD / f"test_a4{a1.EXE}"
a1.nvcc(HERE / "test_a4.cu", exe)
name = "a4_accuracy" + "".join("_" + d.replace("=", "") for d in a1.DEFINES) + ".txt"
a1.run([exe], cwd=a1.LLM, log=args.out / name)
