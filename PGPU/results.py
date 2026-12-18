import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results.csv")

plt.figure(figsize=(8, 5))
plt.plot(df["Resolution"], df["CPU_ms"], marker="o", label="CPU (Single-Threaded)")
plt.plot(df["Resolution"], df["GPU_Total_ms"], marker="s", label="GPU Naive (End-to-End)")
plt.plot(df["Resolution"], df["GPU_Kernel_ms"], marker="^", label="GPU Naive (Kernel Only)")

plt.yscale("log")
plt.xlabel("Image Resolution (Width x Height)")
plt.ylabel("Execution Time (ms, log scale)")
plt.title("2D Convolution Scalability: CPU vs. GPU Naive Implementation")
plt.legend()
plt.grid(True, which="both", linestyle="--", alpha=0.5)
plt.tight_layout()

plt.savefig("scalability_naive.png", dpi=300)
plt.show()