"""Interim curves: held-out accuracy and question cut rate vs update, StepJEPA on the H-Net vs the matched written baseline."""
import json, sys
sys.path.insert(0, "scripts")
from figstyle import plt, BLUE, ORANGE, INK2, MUTED, GRID, BASE

def evals(path):
    out = []
    for l in open(path):
        d = json.loads(l)
        if "valid" in d:
            out.append((d["step"], d["valid"]["acc"] * 100, d["health"]["reason_bpb"]))
    return out

runs = [("StepJEPA (step vectors)", sys.argv[1], BLUE), ("written reasoning (baseline)", sys.argv[2], ORANGE)]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)
for name, p, c in runs:
    e = evals(p)
    if not e: continue
    s, acc, qc = zip(*e)
    axs[0].plot(s, acc, "-o", color=c, lw=2, ms=4, label=name)
    axs[1].plot(s, qc, "-o", color=c, lw=2, ms=4, label=name)
    axs[0].annotate(f"{acc[-1]:.0f}%", (s[-1], acc[-1]), xytext=(5, 0), textcoords="offset points", color=c, fontsize=9, va="center")
for ax, t, yl in ((axs[0], "held-out problems right", (0, 105)), (axs[1], "loss on reasoning text, bits per byte (lower is better)", (0, 1.6))):
    ax.set_title(t, fontsize=10, color=INK2, loc="left"); ax.set_ylim(*yl); ax.set_xlabel("update")
    ax.grid(color=GRID, lw=0.8); [ax.spines[k].set_visible(False) for k in ("top", "right")]
    if ax is axs[0]: ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
axs[1].axhline(0.596, color=MUTED, ls=(0, (3, 3)), lw=0.8); axs[1].text(0, 0.63, "starting H-Net", color=MUTED, fontsize=8)
axs[0].legend(frameon=False, fontsize=9, loc="lower right")
fig.suptitle(sys.argv[3], x=0.01, ha="left", fontsize=11.5, fontweight="bold")
fig.text(0.01, 0.01, sys.argv[5] if len(sys.argv) > 5 else "200 held-out problems (2-6 steps), single seed", color=MUTED, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 0.94))
fig.savefig(sys.argv[4]); print("ok")
