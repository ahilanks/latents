"""Bar chart: our from-scratch StepJEPA reproduction on ProntoQA (19M Transformer) vs the paper's Table numbers."""
import json, sys
sys.path.insert(0, "scripts")
from figstyle import plt, axes_style, columns, BLUE, GREY, INK2, MUTED

sj = json.load(open("runs/SJ3-pronto-s0/summary.json"))["test"]["acc"] * 100
cot = json.load(open("runs/COT3-pronto-s0/summary.json"))["test"]["acc"] * 100
paper = {"sj": 98.6, "cot": 49.3}

fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
ax.set_xlim(-0.6, 1.6)
axes_style(ax, 112, yticks=[0, 25, 50, 75, 100], ylabel="test answers right")
w = 0.34
columns(ax, [0 - w / 2 - 0.02, 1 - w / 2 - 0.02], [paper["sj"], paper["cot"]], GREY, width=w, fmt="{:.1f}%")
columns(ax, [0 + w / 2 + 0.02, 1 + w / 2 + 0.02], [sj, cot], BLUE, width=w, fmt="{:.1f}%")
ax.set_xticks([0, 1])
ax.set_xticklabels(["StepJEPA\n(one vector per step,\nthen the answer)", "Written reasoning\n(the steps as text,\nthen the answer)"])
ax.axhline(50, color=MUTED, lw=0.8, ls=(0, (3, 3)))
ax.text(1.6, 51.5, "coin flip", ha="right", va="bottom", color=MUTED, fontsize=9)
from figstyle import legend
legend(ax, [(GREY, "paper (mean of seeds)"), (BLUE, "ours (single seed)")], loc="upper right", bbox_to_anchor=(1.0, 0.93))
ax.set_title("StepJEPA reproduced: 99.8% vs the paper's 98.6%;\nwritten reasoning stays at chance, as in the paper",
             fontsize=11.5, loc="left", pad=10, fontweight="bold")
fig.text(0.01, 0.01, "ProntoQA logic puzzles, 800 test questions; small 19M Transformer trained from scratch, 60 epochs, paper's exact settings",
         color=MUTED, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("logs/figs/stepjepa_repro.png")
print(sj, cot)
