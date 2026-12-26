"""A1 runner. Each sub-mission is one command, run from anywhere:

  python a1.py setup                 S1  data + reference weights (needs internet)
  python a1.py verify                S1  baseline against the PyTorch reference
  python a1.py profile               S2  clean step timing + per-operation GPU time
  python a1.py nsys                  S2  Nsight Systems timeline
  python a1.py report                S2/S3  figures and SUMMARY.md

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
    exe = BUILD / f"test_gpt2fp32cu{EXE}"
    nvcc(LLM / "test_gpt2_fp32.cu", exe)
    text = run([exe], cwd=LLM, log=a.out / "verify.txt")
    if "overall okay: 1" not in text:
        sys.exit("FAILED: baseline does not match the PyTorch reference")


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


def report(a):
    run([sys.executable, HERE / "report.py", a.out, a.tag])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["setup", "verify", "profile", "nsys", "report"])
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--src", type=Path, default=LLM / "train_gpt2_fp32.cu")
    p.add_argument("--tag", default="baseline")
    p.add_argument("-b", type=int, default=4)
    p.add_argument("-t", type=int, default=1024)
    p.add_argument("-n", type=int, default=20)
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    globals()[args.cmd](args)
