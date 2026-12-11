"""Diagram: StepJEPA (arXiv 2611.40377) on an H-Net. Left, the model with the added parts in orange; middle, how it is
trained; right, how it is used at test time. Writes docs/stepjepa_recipe.png."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import plt, INK, INK2, BLUE, ORANGE, GREY  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
fig, axes = plt.subplots(1, 3, figsize=(17, 7.4))
fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.03, wspace=0.05)
fig.suptitle("StepJEPA on the H-Net: one vector per reasoning step, predicted by the main network",
             fontsize=15, weight="bold", y=0.975)

NEW_FILL = "#fdeedd"
OLD_FILL = "#f1f0ec"
MAIN_FILL = "#e6effa"


def box(ax, x, y, w, h, text, color=GREY, fill=OLD_FILL, lw=1.6, size=10.3, weight="normal"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fill, ec=color, lw=lw))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, weight=weight)


def new(ax, x, y, w, h, text, size=10.0):
    box(ax, x, y, w, h, text, color=ORANGE, fill=NEW_FILL, lw=2.2, size=size)


def arrow(ax, a, b, color=INK2, lw=1.6, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


for ax in axes:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

# 1. The model
ax = axes[0]
ax.text(5, 9.65, "1. The H-Net, added parts in orange", ha="center", fontsize=12.5, weight="bold")
X = 3.6
box(ax, X, 1.0, 3.0, 0.8, "bytes")
box(ax, X, 2.4, 3.0, 0.9, "encoder +\nlearned cuts")
box(ax, X, 4.3, 3.0, 1.3, "main network", color=BLUE, fill=MAIN_FILL, lw=2.2, weight="bold")
box(ax, X, 6.3, 3.0, 0.9, "decoder")
box(ax, X, 7.7, 3.0, 0.8, "next byte")
for a, b in [((X, 1.4), (X, 1.95)), ((X, 2.85), (X, 3.65)), ((X, 4.95), (X, 5.85)), ((X, 6.75), (X, 7.3))]:
    arrow(ax, a, b)
new(ax, 8.0, 5.6, 3.3, 1.1, "step summariser:\none vector per step\n(pools the step's bytes)")
new(ax, 8.0, 3.7, 3.3, 1.1, "step vectors fed back\nin as extra inputs\nto the main network")
new(ax, 8.0, 1.8, 3.3, 1.1, "stop signal:\n\"reasoning done?\"")
arrow(ax, (5.1, 6.3), (6.35, 5.75), color=ORANGE, lw=2.0)
arrow(ax, (8.0, 5.05), (8.0, 4.25), color=ORANGE, lw=2.0)
arrow(ax, (6.35, 3.7), (5.1, 4.1), color=ORANGE, lw=2.0)
arrow(ax, (5.1, 4.0), (6.35, 2.0), color=ORANGE, lw=2.0, rad=0.15)
ax.text(5.0, 0.15, "Extra weights: well under 1% of the model", ha="center", fontsize=9.8, color=INK2)

# 2. Training
ax = axes[1]
ax.text(5, 9.65, "2. Training (on written solutions)", ha="center", fontsize=12.5, weight="bold")
box(ax, 5, 8.5, 9.2, 0.9, "question | p=24-6=18. | u=18-9=9. | answer: 9", size=10)
new(ax, 2.6, 6.8, 4.3, 1.0, "summarise each written step\n= the target step vector")
box(ax, 7.4, 6.8, 4.3, 1.0, "main network reads question\n+ earlier step vectors",
    color=BLUE, fill=MAIN_FILL, lw=2.2)
arrow(ax, (2.6, 8.05), (2.6, 7.3))
arrow(ax, (7.4, 8.05), (7.4, 7.3))
new(ax, 5, 5.15, 9.2, 0.9, "predicted next-step vector is pulled toward the target")
arrow(ax, (2.6, 6.3), (3.3, 5.6), color=ORANGE)
arrow(ax, (7.4, 6.3), (6.7, 5.6), color=ORANGE)
ax.text(0.4, 4.1, "Also trained at the same time:", fontsize=10.5, weight="bold", color=INK)
lines = ["- keep step vectors spread out (stops them collapsing to one point)",
         "- decoder rewrites each step's bytes from its vector",
         "- stop signal fires after the last step",
         "- answer bytes, and the normal next-byte loss",
         "- later: the model feeds in its own predicted steps"]
for i, s in enumerate(lines):
    ax.text(0.4, 3.45 - 0.62 * i, s, fontsize=10, color=INK2)

# 3. Test time
ax = axes[2]
ax.text(5, 9.65, "3. Test time", ha="center", fontsize=12.5, weight="bold")
box(ax, 5, 8.4, 6.0, 0.9, "question (bytes)")
box(ax, 5, 6.7, 6.0, 1.1, "main network", color=BLUE, fill=MAIN_FILL, lw=2.2, weight="bold")
arrow(ax, (5, 7.95), (5, 7.25))
new(ax, 5, 4.9, 6.0, 0.9, "predicted step vector (no bytes written)")
arrow(ax, (5, 6.15), (5, 5.35), color=ORANGE, lw=2.0)
arrow(ax, (8.0, 4.9), (8.0, 6.6), color=ORANGE, lw=2.2, rad=0.6)
ax.text(9.55, 5.75, "fed back,\nrepeat", fontsize=9.8, color=ORANGE, ha="center", va="center")
new(ax, 5, 3.3, 6.0, 0.9, "stop signal says done?")
arrow(ax, (5, 4.45), (5, 3.75), color=ORANGE, lw=2.0)
box(ax, 5, 1.7, 6.0, 0.9, "decoder writes only the answer bytes")
arrow(ax, (5, 2.85), (5, 2.15))
ax.text(5, 0.6, "Any step vector can be written out as text\nto check what the model was thinking.",
        ha="center", fontsize=9.8, color=INK2)

out = ROOT / "docs" / "stepjepa_recipe.png"
fig.savefig(out, dpi=150, facecolor="white")
print(out)
