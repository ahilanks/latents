"""How many directions do StepJEPA-style step latents already use in our H-Nets? (measurement only, no training)

StepJEPA (arXiv 2611.40377) pools the final hidden states over each reasoning step into one latent. Here, per written
step of the arithmetic chain (one equation segment, e.g. "c=42*3=26."), teacher-forced on question + solution + answer:
  step_bytes  mean of the decoder's final hidden states (input of the LM head) over the step's bytes      (D0)
  step_main   mean of the main-network outputs (full width, as the health panel) of chunks starting in it  (D1)
  chunks      every chunk's main-network output (all bytes of the documents)                               (D1)
Web reference (FineWeb-Edu val): chunks, and sentence-pooled versions of the two step latents.
Per set: participation ratio (latents/health.py, the health panel's main_rank), entropy effective rank, PCA
directions for 90% / 99% of variance, the same for an isotropic Gaussian of the same N x D, and (reasoning steps)
the share of variance explained by step index. Also after LayerNorm (StepJEPA normalises its step latents).

usage: python scripts/stepjepa_rank.py [--n 2000] [--fig_only]   -> logs/stepjepa/rank.json, logs/figs/stepjepa_rank.png
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from latents.health import participation_ratio  # noqa: E402
from latents.models import model_forward  # noqa: E402
from latents.tasks import SEP, document, problem  # noqa: E402
from show_cuts import load_any  # noqa: E402

L = 8192
torch.set_num_threads(4)
CAP = 20000  # rows per set (health uses 20000 chunks)


def test_problems(n):
    """data/task_arith/test.jsonl as latents.tasks.write makes it (seed 0: Random(1), steps 2..8)."""
    trng = random.Random(1)
    return [problem(trng, 2 + i % 7) for i in range(n)]


def run_rows(model, mc, rows):
    """rows: list of uint8 arrays of length L. Returns per row: decoder final states (L, D0), boundary positions,
    main outputs (n_chunks, D1)."""
    cap = {}
    hk = model.lm_head.register_forward_pre_hook(lambda mod, args: cap.__setitem__("h", args[0]))
    res = []
    try:
        for i in range(0, len(rows), 8):
            x = torch.from_numpy(np.stack(rows[i:i + 8]).astype(np.int64)).cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = model_forward(model, x, mc)
            B = x.shape[0]
            h = cap["h"].float().view(B, L, -1)
            m = out.bpred[0].boundary_mask.view(B, L).cpu()
            z = out.z_full.float()
            k = 0
            for b in range(B):
                pos = torch.nonzero(m[b]).flatten()
                res.append((h[b], pos.numpy(), z[k:k + len(pos)]))
                k += len(pos)
    finally:
        hk.remove()
    return res


def pool(res, spans_per_row):
    """spans_per_row[r] = [(start, end, label)], byte spans [start, end). Returns byte-mean, main-mean (or None if no
    chunk starts in the span), labels."""
    sb, sm, lab, nomain = [], [], [], 0
    for (h, pos, z), spans in zip(res, spans_per_row):
        for s, e, l in spans:
            sb.append(h[s:e].mean(0))
            j = torch.from_numpy(np.nonzero((pos >= s) & (pos < e))[0]).to(z.device)
            if len(j) == 0:
                nomain += 1
                sm.append(None)
            else:
                sm.append(z[j].mean(0))
            lab.append(l)
    keep = [i for i, v in enumerate(sm) if v is not None]
    return (torch.stack(sb), torch.stack([sm[i] for i in keep]), np.array(lab), np.array(lab)[keep], nomain)


def stats(x, labels=None, seed=0):
    x = x.float().cuda()
    g = torch.Generator().manual_seed(seed)
    if x.shape[0] > CAP:
        x = x[torch.randperm(x.shape[0], generator=g)[:CAP]]
        labels = None if labels is None else labels  # labels only used on un-subsampled sets
    N, D = x.shape
    xc = x - x.mean(0)
    ev = torch.linalg.eigvalsh(xc.T.double() @ xc.double() / max(N - 1, 1)).clamp(min=0).flip(0)
    p = ev / ev.sum()
    cum = torch.cumsum(p, 0)
    gauss = torch.randn(N, D, generator=g).cuda()
    gev = torch.linalg.eigvalsh(((gauss - gauss.mean(0)).T @ (gauss - gauss.mean(0))).double() / (N - 1)).clamp(min=0)
    gp = gev / gev.sum()
    r = dict(N=N, D=D, pr=participation_ratio(x),
             erank=float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum())),
             pc90=int((cum < 0.90).sum()) + 1, pc99=int((cum < 0.99).sum()) + 1,
             top1_share=float(p[0]), gauss_pr=participation_ratio(gauss),
             gauss_erank=float(torch.exp(-(gp[gp > 0] * gp[gp > 0].log()).sum())))
    if labels is not None and len(labels) == N:
        tot = float(xc.pow(2).sum())
        lt = torch.from_numpy(labels).cuda()
        between = sum(float((lt == v).sum()) * float((x[lt == v].mean(0) - x.mean(0)).pow(2).sum())
                      for v in np.unique(labels))
        r["share_step_index"] = between / tot
    return r


def ln(x):
    return F.layer_norm(x.float(), x.shape[-1:])


def reasoning(model, mc, n):
    probs = test_problems(n)
    rows, spans, cur, cspans = [], [], bytearray(), []
    for p in probs:
        d = bytes([SEP]) + document(p)
        if len(cur) + len(d) > L:
            rows.append(np.frombuffer(bytes(cur.ljust(L, bytes([SEP]))), dtype=np.uint8))
            spans.append(cspans)
            cur, cspans = bytearray(), []
        off = len(cur) + 1 + len(p["q"])
        for k, seg in enumerate(p["cot"].strip().split(" ")):
            i = p["cot"].index(seg, 0 if k == 0 else cspans[-1][1] - off)
            cspans.append((off + i, off + i + len(seg), k))
            assert d[1 + len(p["q"]) + i: 1 + len(p["q"]) + i + len(seg)].decode() == seg
        cur += d
    rows.append(np.frombuffer(bytes(cur.ljust(L, bytes([SEP]))), dtype=np.uint8))
    spans.append(cspans)
    res = run_rows(model, mc, rows)
    sb, sm, lb, lm, nomain = pool(res, spans)
    # chunks of the real documents only (not the padding tail)
    last = [max(e for _, e, _ in sp) for sp in spans]
    ch = torch.cat([z[pos < e + 10] for (h, pos, z), e in zip(res, last)])
    out = {"step_bytes": stats(sb, lb), "step_main": stats(sm, lm), "chunks": stats(ch),
           "step_bytes_ln": stats(ln(sb), lb), "step_main_ln": stats(ln(sm), lm),
           "n_steps": len(lb), "steps_without_chunk": nomain}
    return out


def web(model, mc, nrows):
    val = np.fromfile(ROOT / "data/fwe/val.u8", dtype=np.uint8)
    rows = [val[i * L:(i + 1) * L] for i in range(nrows)]
    spans = []
    for r in rows:
        s = bytes(r)
        ends = [m.end() for m in re.finditer(rb"[.!?](?=[\s\xfe])|\n", s)]
        sp = [(a, b, 0) for a, b in zip(ends[:-1], ends[1:]) if b - a >= 10]
        spans.append(sp)
    res = run_rows(model, mc, rows)
    sb, sm, _, _, nomain = pool(res, spans)
    ch = torch.cat([z for _, _, z in res])
    return {"sent_bytes": stats(sb), "sent_main": stats(sm), "chunks": stats(ch),
            "sent_bytes_ln": stats(ln(sb)), "sent_main_ln": stats(ln(sm)),
            "n_sentences": len(sb), "sentences_without_chunk": nomain}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--web_rows", type=int, default=128)
    ap.add_argument("--fig_only", action="store_true")
    a = ap.parse_args()
    if a.fig_only:
        return figure()
    out = {}
    for run in ("C-B1-plain-cot", "side-f3-plain-s1", "side-p06-plain-s0"):
        cfg, model, _ = load_any(f"runs/{run}", "cuda")
        mc = cfg["model"]
        out[run] = {}
        if run != "side-p06-plain-s0":
            out[run]["reasoning"] = reasoning(model, mc, a.n)
        out[run]["web"] = web(model, mc, a.web_rows)
        print(run, json.dumps(out[run], indent=None)[:3000], flush=True)
        del model
        torch.cuda.empty_cache()
    p = ROOT / "logs/stepjepa"
    p.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(p / "rank.json", "w"), indent=1)
    print("wrote", p / "rank.json")
    figure()


def figure():
    """logs/figs/stepjepa_rank.png from logs/stepjepa/rank.json."""
    import figstyle as fs
    import matplotlib.pyplot as plt
    d = json.load(open(ROOT / "logs/stepjepa/rank.json"))
    groups = [("reasoning model\non reasoning", d["C-B1-plain-cot"]["reasoning"], "step"),
              ("web model (3B bytes)\non reasoning", d["side-f3-plain-s1"]["reasoning"], "step"),
              ("reasoning model\non web text", d["C-B1-plain-cot"]["web"], "sent"),
              ("web model (3B bytes)\non web text", d["side-f3-plain-s1"]["web"], "sent"),
              ("web model (0.6B bytes)\non web text", d["side-p06-plain-s0"]["web"], "sent")]
    fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=200)
    used = fs.titles(fig, "On reasoning, pooled step latents already use only about 7-16 of their 256-512 directions",
                     "Effective number of directions (participation ratio) of one vector per written reasoning step "
                     "(per sentence on web text), pooled from the byte-level output or from the main network, and of "
                     "single main-network chunks. Random vectors of the same size would score about 250 (byte level) "
                     "and 490 (main network). Normal H-Nets, single seed, no training.")
    fig.subplots_adjust(left=0.07, right=0.99, top=1 - used - 0.03, bottom=0.14)
    ymax = 140
    fs.axes_style(ax, ymax, yticks=[0, 25, 50, 75, 100, 125], pct=False, ylabel="effective number of directions")
    ax.set_xlim(-0.6, len(groups) - 0.4)
    w = 0.25
    for j, (key, col) in enumerate([("bytes", fs.BLUE), ("main", fs.ORANGE), ("chunks", fs.GREY)]):
        hs = [g[1][key if key == "chunks" else f"{g[2]}_{key}"]["pr"] for g in groups]
        fs.columns(ax, [i + (j - 1) * (w + 0.03) for i in range(len(groups))], hs, col, width=w,
                   labels=[f"{h:.0f}" if h >= 10 else f"{h:.1f}" for h in hs], fontsize=9)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=9.5, color=fs.INK, linespacing=1.25)
    fs.legend(ax, [(fs.BLUE, "step / sentence latent, byte level (256 wide)"),
                   (fs.ORANGE, "step / sentence latent, main network (512 wide)"),
                   (fs.GREY, "single chunk, main network (512 wide)")], loc="upper left", bbox_to_anchor=(0.0, 1.0))
    (ROOT / "logs/figs").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "logs/figs/stepjepa_rank.png")
    print("wrote", ROOT / "logs/figs/stepjepa_rank.png")


if __name__ == "__main__":
    main()
