"""Generate an instrumented copy of a train_gpt2_fp32.cu-style file. The input file is not changed.
usage: python instrument.py <input.cu> <output.cu>
"""
import re
import sys

# functions to time -> extra scope argument (FLOPs of a hand-written GEMM; cuBLAS calls count their own)
SCOPES = {
    "encoder_forward": "", "encoder_backward": "", "layernorm_forward": "", "layernorm_backward": "",
    "matmul_forward": ' + (" " + prof_dims(OC, B * T, C)), 2.0 * B * T * C * OC', "matmul_backward": "",
    "attention_forward": "", "attention_backward": "", "residual_forward": "",
    "gelu_forward": "", "gelu_backward": "", "fused_classifier3": "",
    "gpt2_forward": "", "gpt2_zero_grad": "", "gpt2_backward": "", "gpt2_update": "",
}


def instrument(src):
    # prof.h goes right after the cuBLAS handle: cudaCheck and cublas are declared by then
    anchor = "cublasHandle_t cublas_handle;"
    assert src.count(anchor) == 1, f"expected exactly one '{anchor}'"
    src = src.replace(anchor, anchor + '\n#include "prof.h"')
    for fn, extra in SCOPES.items():
        src, n = re.subn(rf"^(void {fn}\([^)]*\)\s*\{{)", rf'\1\n    PROF_SCOPE(std::string("{fn}"){extra});', src, flags=re.M)
        if n != 1:
            print(f"warning: {fn}: {n} definitions found, expected 1", file=sys.stderr)
    return src


if __name__ == "__main__":
    text = open(sys.argv[1], encoding="utf-8").read()
    with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as f:
        f.write(instrument(text))
