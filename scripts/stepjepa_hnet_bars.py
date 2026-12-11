"""Test accuracy (2,000 problems, 2-8 steps): StepJEPA on the H-Net vs the plain H-Net variants."""
import sys
sys.path.insert(0, "scripts")
from figstyle import plt, axes_style, columns, GREY, ORANGE, BLUE, MUTED
names = ["written-reasoning\nH-Net (start)", "+4,000 updates\nwritten reasoning\n(fast byte learning)",
         "+4,000 updates\nwritten reasoning\n(StepJEPA's settings)", "StepJEPA\non the H-Net\n(3rd attempt)"]
vals = [94.7, 96.7, 94.0, 12.2]
fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=150)
ax.set_xlim(-0.6, 3.6)
axes_style(ax, 110, yticks=[0, 25, 50, 75, 100], ylabel="test answers right (2,000 problems)")
columns(ax, range(4), vals, [GREY, ORANGE, ORANGE, BLUE], width=0.5, fmt="{:.1f}%")
ax.set_xticks(range(4)); ax.set_xticklabels(names)
ax.set_title("StepJEPA on the H-Net so far: 12% vs 94-97% for plain written reasoning", loc="left", fontsize=11.5,
             fontweight="bold")
fig.text(0.01, 0.01, "single seed; StepJEPA answers from its step vectors only; the 4th attempt (healthier H-Net) is training",
         color=MUTED, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("logs/figs/stepjepa_hnet_test.png")
