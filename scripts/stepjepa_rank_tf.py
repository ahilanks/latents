"""Reference for scripts/stepjepa_rank.py: the same latent statistics on the off-the-shelf Transformers StepJEPA
(arXiv 2611.40377) starts from (GPT-2 124M, Llama-3.2-1B-Instruct; their trained weights are not released).

Per model, final hidden states (the LM head's input, after the final norm), on the same 2000 arithmetic problems and the
same web validation bytes as the H-Net measurement:
  reasoning  step_ctx    mean of the final states over each written step's tokens, run in context (q + cot + answer)
             step_alone  the same with each step run alone, as StepJEPA's encoder does (BOS + step text)
             tokens      single token states (the counterpart of single H-Net chunks)
  web        sent        mean over each sentence in 1024-token windows;  tokens  single token states
Statistics as in stepjepa_rank.stats (participation ratio, entropy rank, directions for 90/99% of the variance,
top-direction share, share explained by the step index); each also after a per-vector LayerNorm ("_ln").
usage: python scripts/stepjepa_rank_tf.py [--n 2000] [--web_windows 48]   -> logs/stepjepa/rank_tf.json
       python scripts/stepjepa_rank_tf.py --fig   -> logs/figs/stepjepa_rank_vs_tf.png (with the H-Net numbers)
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from stepjepa_rank import ln, stats, test_problems  # noqa: E402
from latents.tasks import document  # noqa: E402

MODELS = {"GPT-2 124M": "openai-community/gpt2", "Llama-3.2-1B-Instruct": "unsloth/Llama-3.2-1B-Instruct"}


def final_states(model, tok, texts, max_len):
    """Per text: (final hidden states (T, D) float on GPU, offsets (T, 2))."""
    out = []
    for t in texts:
        enc = tok(t, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=max_len)
        off = enc.pop("offset_mapping")[0].numpy()
        with torch.no_grad():
            h = model(**{k: v.cuda() for k, v in enc.items()}, output_hidden_states=True).hidden_states[-1][0]
        out.append((h.float(), off))
    return out


def span_mean(h, off, s, e):
    j = np.nonzero((off[:, 1] > s) & (off[:, 0] < e) & (off[:, 1] > off[:, 0]))[0]
    return h[torch.from_numpy(j).cuda()].mean(0) if len(j) else None


def both(x, lab=None):
    return {"raw": stats(x, lab), "ln": stats(ln(x), lab)}


def reasoning(model, tok, n):
    probs = test_problems(n)
    ctx, alone, lab, toks = [], [], [], []
    docs = [document(p) for p in probs]
    docs = [d.decode() if isinstance(d, (bytes, bytearray)) else d for d in docs]
    for p, d, (h, off) in zip(probs, docs, final_states(model, tok, docs, 1024)):
        base = len(p["q"])
        pos = 0
        for k, seg in enumerate(p["cot"].strip().split(" ")):
            i = p["cot"].index(seg, pos)
            pos = i + len(seg)
            v = span_mean(h, off, base + i, base + i + len(seg))
            if v is not None:
                ctx.append(v)
                lab.append(k)
        toks.append(h[1:] if tok.bos_token and h.shape[0] > 1 else h)
    steps = [seg for p in probs for seg in p["cot"].strip().split(" ")]
    for h, off in final_states(model, tok, steps, 64):
        keep = off[:, 1] > off[:, 0]  # drop BOS / special tokens
        alone.append(h[torch.from_numpy(np.nonzero(keep)[0]).cuda()].mean(0))
    lab = np.array(lab)
    return {"step_ctx": both(torch.stack(ctx), lab), "step_alone": both(torch.stack(alone), lab),
            "tokens": both(torch.cat(toks)), "n_steps": len(lab)}


def web(model, tok, nwin):
    val = np.fromfile(ROOT / "data/fwe/val.u8", dtype=np.uint8)
    texts = [bytes(val[i * 4096:(i + 1) * 4096]).decode("utf-8", "ignore").replace("\xfe", " ") for i in range(nwin)]
    sents, toks = [], []
    for t, (h, off) in zip(texts, final_states(model, tok, texts, 1024)):
        covered = int(off[:, 1].max())
        ends = [m.end() for m in re.finditer(r"[.!?](?=\s)|\n", t[:covered])]
        for a, b in zip(ends[:-1], ends[1:]):
            if b - a >= 10:
                v = span_mean(h, off, a, b)
                if v is not None:
                    sents.append(v)
        toks.append(h[1:])
    return {"sent": both(torch.stack(sents)), "tokens": both(torch.cat(toks)), "n_sentences": len(sents)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--web_windows", type=int, default=48)
    a = ap.parse_args()
    res = {}
    for name, repo in MODELS.items():
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16).cuda().eval()
        res[name] = {"reasoning": reasoning(model, tok, a.n), "web": web(model, tok, a.web_windows),
                     "d_model": model.config.hidden_size}
        print(name, json.dumps({k: {s: v["raw"]["pr"] for s, v in d.items() if isinstance(v, dict)}
                                for k, d in res[name].items() if isinstance(d, dict)}), flush=True)
        del model
        torch.cuda.empty_cache()
    out = ROOT / "logs/stepjepa/rank_tf.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(out)



def figure():
    """logs/figs/stepjepa_rank_vs_tf.png: H-Net step / sentence / chunk latents next to GPT-2 and Llama-3.2-1B."""
    import figstyle as fs
    import matplotlib.pyplot as plt
    h = json.load(open(ROOT / "logs/stepjepa/rank.json"))
    t = json.load(open(ROOT / "logs/stepjepa/rank_tf.json"))
    models = [("H-Net, web model (3B bytes)\nmain network, 512 wide", fs.BLUE,
               [h["side-f3-plain-s1"]["reasoning"]["step_main"], h["side-f3-plain-s1"]["web"]["sent_main"],
                h["side-f3-plain-s1"]["web"]["chunks"]]),
              ("H-Net, reasoning model\nmain network, 512 wide", fs.AQUA,
               [h["C-B1-plain-cot"]["reasoning"]["step_main"], h["C-B1-plain-cot"]["web"]["sent_main"],
                h["C-B1-plain-cot"]["web"]["chunks"]]),
              ("GPT-2 124M, 768 wide", fs.GREY,
               [t["GPT-2 124M"]["reasoning"]["step_ctx"]["raw"], t["GPT-2 124M"]["web"]["sent"]["raw"],
                t["GPT-2 124M"]["web"]["tokens"]["raw"]]),
              ("Llama-3.2-1B, 2048 wide", fs.ORANGE,
               [t["Llama-3.2-1B-Instruct"]["reasoning"]["step_ctx"]["raw"], t["Llama-3.2-1B-Instruct"]["web"]["sent"]["raw"],
                t["Llama-3.2-1B-Instruct"]["web"]["tokens"]["raw"]])]
    groups = ["one vector per\narithmetic step", "one vector per\nweb sentence", "single chunks / tokens\non web text"]
    fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=200)
    used = fs.titles(fig, "H-Net vectors are as spread out as Llama's on web text and about half on arithmetic steps; GPT-2's are on one direction",
                     "Effective number of directions (participation ratio) of the final states, averaged per step or "
                     "sentence, before any StepJEPA training. GPT-2 and Llama-3.2-1B are the off-the-shelf models "
                     "StepJEPA starts from (its trained weights are not released). Single seed, no training.")
    fig.subplots_adjust(left=0.07, right=0.99, top=1 - used - 0.03, bottom=0.12)
    fs.axes_style(ax, 140, yticks=[0, 25, 50, 75, 100, 125], pct=False, ylabel="effective number of directions")
    ax.set_xlim(-0.6, len(groups) - 0.4)
    w = 0.19
    for j, (name, col, vals) in enumerate(models):
        hs = [v["pr"] for v in vals]
        fs.columns(ax, [i + (j - 1.5) * (w + 0.02) for i in range(len(groups))], hs, col, width=w,
                   labels=[f"{x:.0f}" if x >= 10 else f"{x:.1f}" for x in hs], fontsize=9)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, fontsize=9.5, color=fs.INK, linespacing=1.25)
    fs.legend(ax, [(c, n.replace("\n", ", ")) for n, c, _ in models], loc="upper left", bbox_to_anchor=(0.0, 1.0))
    out = ROOT / "logs/figs/stepjepa_rank_vs_tf.png"
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    figure() if "--fig" in sys.argv else main()
