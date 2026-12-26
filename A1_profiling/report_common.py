"""Colors, style and operation categories shared by report.py and compare.py."""
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
T4_PEAK = 8.1  # TFLOPS FP32: 2560 cores x 2 FLOP x 1.59 GHz boost
def style():
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False})


def category(op):
    if op.startswith("matmul_forward"):
        return "GEMM: linear forward"
    if ">sgemm" in op:
        return "GEMM: linear backward" if op.startswith("matmul") else "GEMM: attention"
    return {"matmul_backward": "Bias gradient", "attention_forward": "Attention softmax + permute",
            "attention_backward": "Attention softmax + permute",
            "layernorm_forward": "LayerNorm", "layernorm_backward": "LayerNorm",
            "gelu_forward": "GELU", "gelu_backward": "GELU", "residual_forward": "Residual add",
            "encoder_forward": "Embedding", "encoder_backward": "Embedding",
            "fused_classifier3": "Softmax + loss", "gpt2_update": "AdamW"}.get(op, "Idle, copies, zero-grad")


