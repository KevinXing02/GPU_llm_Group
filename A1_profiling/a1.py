"""A1 runner. Each sub-mission is one command, run from anywhere:

  python a1.py setup                 S1  data + reference weights (needs internet)
  python a1.py verify                S1  baseline against the PyTorch reference
  python a1.py profile               S2  clean step timing + per-operation GPU time
  python a1.py nsys                  S2  Nsight Systems timeline
  python a1.py ncu                   S4  Nsight Compute counters for the roofline
  python a1.py report                S2-S4  figures and SUMMARY.md of one version
  python a1.py compare               S5/S6  step time and categories of several versions

Common options: --out DIR, --src FILE.cu (profile another version), --tag NAME, -b, -t, -n
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LLM = HERE.parent / "llm.c-master"
BUILD = HERE / "build"
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""


def run(cmd, log=None, **kw):
    """Run a command, echo its output, optionally save it, and stop on failure."""
    print("$", " ".join(map(str, cmd)), flush=True)
    p = subprocess.Popen(list(map(str, cmd)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", **kw)
    lines = []
    for line in p.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    if log:
        Path(log).write_text("".join(lines), encoding="utf-8")
    if p.wait() != 0:
        sys.exit(f"FAILED (exit code {p.returncode}): {cmd[0]}")
    return "".join(lines)


def smi(query):
    r = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"], capture_output=True, text=True)
    return r.stdout.strip().splitlines()[0]


def nvcc(src, exe):
    """Same optimisation flags as the llm.c Makefile, plus the exact GPU architecture."""
    BUILD.mkdir(exist_ok=True)
    arch = smi("compute_cap").replace(".", "")
    cmd = ["nvcc", "-O3", "--use_fast_math", "-t=0", f"-arch=sm_{arch}", "-lineinfo", f"-I{LLM}", f"-I{HERE}"]
    if WIN:
        cmd += ["-std=c++20", "-Xcompiler", "/EHsc /W0 /nologo /Ox /Zc:preprocessor", f"-I{LLM / 'dev'}"]
    else:
        cmd += ["-std=c++17"]
    run(cmd + [src, "-lcublas", "-o", exe])


def build_profiler(a):
    sys.path.insert(0, str(HERE))
    from instrument import instrument
    d = BUILD / a.tag
    d.mkdir(parents=True, exist_ok=True)
    (d / "instrumented.cu").write_text(instrument(Path(a.src).read_text(encoding="utf-8")), encoding="utf-8")
    shutil.copy(HERE / "profile_main.cu", d)
    exe = d / f"profile_gpt2{EXE}"
    nvcc(d / "profile_main.cu", exe)
    return exe


def setup(a):
    run([sys.executable, "dev/data/tinyshakespeare.py"], cwd=LLM)
    # one PyTorch step writes gpt2_124M.bin, the tokenizer and the reference logits/loss/gradients
    run([sys.executable, "train_gpt2.py", "--num_iterations=1"], cwd=LLM)


def verify(a):
    """Compare --src with the PyTorch reference (logits, loss, all gradients, 10 training losses)."""
    d = BUILD / a.tag
    d.mkdir(parents=True, exist_ok=True)
    test = (LLM / "test_gpt2_fp32.cu").read_text(encoding="utf-8")
    src = Path(a.src).resolve().as_posix()
    (d / "test_main.cu").write_text(test.replace('#include "train_gpt2_fp32.cu"', f'#include "{src}"'), encoding="utf-8")
    exe = d / f"test_gpt2{EXE}"
    nvcc(d / "test_main.cu", exe)
    text = run([exe], cwd=LLM, log=a.out / f"{a.tag}_verify.txt")
    if "overall okay: 1" not in text:
        sys.exit(f"FAILED: {a.tag} does not match the PyTorch reference")


def profile(a):
    exe = build_profiler(a)
    size = ["-b", a.b, "-t", a.t, "-n", a.n]
    # clocks and power are logged because a 70 W T4 does not hold its boost clock under load
    with open(a.out / f"{a.tag}_clocks.csv", "w") as f:
        mon = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu,utilization.gpu",
                                "--format=csv,nounits", "-lms", "200"], stdout=f)
        try:
            run([exe, *size, "-p", 0, "-o", a.out / f"{a.tag}_clean"], cwd=LLM, log=a.out / f"{a.tag}_clean.txt")
        finally:
            mon.terminate()
            mon.wait()
    run([exe, *size, "-p", 1, "-o", a.out / f"{a.tag}_events"], cwd=LLM, log=a.out / f"{a.tag}_events.txt")
    (a.out / f"{a.tag}_config.txt").write_text(f"{smi('name')}\n{a.b}\n{a.t}\n{a.n}\n")


def nsys(a):
    exe = build_profiler(a)
    tool = shutil.which("nsys") or next(iter(sorted(glob.glob("/opt/nvidia/nsight-systems/*/bin/nsys"))), None)
    if not tool:
        sys.exit("nsys not found")
    rep = a.out / f"{a.tag}_nsys"
    run([tool, "profile", "-t", "cuda,nvtx", "-f", "true", "-o", rep, exe, "-b", a.b, "-t", a.t, "-n", 3, "-w", 2,
         "-p", 0, "-o", BUILD / "nsys_run"], cwd=LLM)
    run([tool, "stats", "-r", "cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum,nvtx_kern_sum", "--format", "csv",
         "--force-overwrite", "true", "-o", rep, f"{rep}.nsys-rep"], log=a.out / f"{a.tag}_nsys_stats.txt")


NCU_METRICS = ("gpu__time_duration.sum,dram__bytes.sum,"
               "sm__sass_thread_inst_executed_op_ffma_pred_on.sum,sm__sass_thread_inst_executed_op_fadd_pred_on.sum,"
               "sm__sass_thread_inst_executed_op_fmul_pred_on.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,"
               "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed")


def ncu(a):
    """Hardware counters of every kernel in one training step: FLOPs and DRAM bytes for the roofline."""
    exe = build_profiler(a)
    tool = shutil.which("ncu") or next(iter(sorted(glob.glob("/usr/local/cuda*/bin/ncu"))), None)
    if not tool:
        sys.exit("ncu not found")
    csv = run([tool, "--clock-control", "none", "--nvtx", "--nvtx-include", "last_step/", "--metrics", NCU_METRICS, "--csv", "--page", "raw",
               exe, "-b", a.b, "-t", a.t, "-n", 1, "-w", 1, "-p", 0, "-o", BUILD / "ncu_run"], cwd=LLM)
    if "ERR_NVGPUCTRPERM" in csv:
        sys.exit("ncu has no permission for GPU performance counters on this machine")
    rows = [l for l in csv.splitlines() if l.startswith('"')]
    (a.out / f"{a.tag}_ncu.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"{len(rows) - 2} kernels written to {a.tag}_ncu.csv")


def report(a):
    run([sys.executable, HERE / "report.py", a.out, a.tag])


def compare(a):
    run([sys.executable, HERE / "compare.py", a.out, a.tags])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["setup", "verify", "profile", "nsys", "ncu", "report", "compare"])
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--src", type=Path, default=LLM / "train_gpt2_fp32.cu")
    p.add_argument("--tag", default="baseline")
    p.add_argument("--tags", default="baseline,a1", help="for compare: versions, first one is the reference")
    p.add_argument("-b", type=int, default=4)
    p.add_argument("-t", type=int, default=1024)
    p.add_argument("-n", type=int, default=20)
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    globals()[args.cmd](args)
