import matplotlib.pyplot as plt
from pathlib import Path

budgets = [2, 4, 6, 8, 12]
random_acc = [0.571, 0.686, 0.714, 0.829, 0.943]
fixed_acc = [0.514, 0.629, 0.714, 0.857, 0.943]
ppo_acc = [0.629, 0.829, 0.800, 0.886, 0.800]

plt.figure(figsize=(8, 5), dpi=150)
plt.plot(budgets, random_acc, marker="o", linestyle="--", label="Random Selection", color="#6c757d")
plt.plot(budgets, fixed_acc, marker="s", linestyle="--", label="Fixed Raster Scan", color="#0d6efd")
plt.plot(budgets, ppo_acc, marker="^", linewidth=2.5, markersize=8, label="PPO Active Policy (RL)", color="#d63384")

# Annotate the biggest win (Budget 4)
plt.annotate(
    "+14.3% vs Random\n(2x compute savings)",
    xy=(4, 0.829),
    xytext=(4.3, 0.88),
    arrowprops=dict(arrowstyle="->", color="#d63384", lw=1.2),
    fontsize=9,
    color="#d63384",
    fontweight="bold",
)

plt.title("ActiveVision: Inspection Accuracy vs. Patch Budget (MVTec AD metal_nut)")
plt.xlabel("Inspection Budget (Max Patches Out of 16)")
plt.ylabel("Image-Level Accuracy (Unseen Test Set)")
plt.xticks(budgets)
plt.ylim(0.45, 1.0)
plt.grid(True, alpha=0.3)
plt.legend(loc="lower right")
plt.tight_layout()

out_path = Path("experiments/results/activevision_quality_vs_compute.png")
out_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out_path)
print(f"Saved plot to {out_path}")