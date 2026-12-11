"""Figure for the where-it-fails diagnostic (logs/stepjepa/where_fails_SJH3.txt)."""
import re, sys
import numpy as np
sys.path.insert(0, "scripts")
from figstyle import plt, axes_style, columns, legend, GREY, BLUE, ORANGE, MUTED
rows = open("logs/stepjepa/where_fails_SJH3.txt").read().strip().split("\n")
R, D = [], []
for r in rows:
    R.append([float(v) for v in re.search(r"R\(g/tf/ro\)=([\d.]+)/([\d.]+)/([\d.]+)", r).groups()])
    D.append([float(re.search(k + r"=\(([\d.]+), ([\d.]+)", r).group(2)) for k in ("g", "tf", "ro")])
R, D = np.mean(R, 0) * 100, np.mean(D, 0) * 100
fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=150)
ax.set_xlim(-0.6, 2.6)
axes_style(ax, 112, yticks=[0, 25, 50, 75, 100], ylabel="share right (200 held-out problems)")
w = 0.34
columns(ax, [i - w / 2 - 0.02 for i in range(3)], D, GREY, width=w, fmt="{:.0f}%")
columns(ax, [i + w / 2 + 0.02 for i in range(3)], R, BLUE, width=w, fmt="{:.0f}%")
ax.set_xticks(range(3)); ax.set_xticklabels(["true step vectors", "predicted from the\ntrue previous steps", "predicted from its own\nprevious predictions (test)"])
legend(ax, [(GREY, "step written back exactly right"), (BLUE, "final answer right")], loc="upper right")
ax.set_title("Single predicted steps are mostly right (82%), but the answer part can't read\npredicted vectors (26%) and errors pile up over the steps (28%)", loc="left", fontsize=11, fontweight="bold")
fig.text(0.01, 0.01, "third StepJEPA attempt on the H-Net, single seed; averaged over 2-6-step problems", color=MUTED, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("logs/figs/stepjepa_where_fails.png")
print(D, R)
