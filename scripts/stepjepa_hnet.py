"""StepJEPA on the finished written-reasoning H-Net (runs/C-B1-plain-cot), the paper's recipe for pretrained backbones,
against the same H-Net fine-tuned the same way on ordinary written reasoning. Single seed (exploration).

  --mode stepjepa   latents/stepjepa_hnet.py with the loss and evaluation of scripts/stepjepa_repro.py (unchanged):
                    the paper's pretrained-backbone settings (Table 16 refined / pretrained rows, chosen with the Gemini
                    reviewer, logs/neon/review_e.md): K 2, M 2, S_ro 3, p_ro 0.35 (ramped over the first half),
                    shared latent RoPE with J 32, no step embeddings, SIGReg on gold and predicted latents, w_cot 1
                    (ordinary written-reasoning loss on the same problems alongside), alpha_g 0.5, p_drop 0,
                    step canvas 16 bytes, answer canvas 4 bytes ("86" then newlines), s_0 = "start .", T_max 12;
                    stop-gradient JEPA target (the paper's; not end to end)
  --mode cot        the fair baseline: the same H-Net, same problems, updates, batch and optimizer, written reasoning only
Problems: latents/tasks.py, 2-6 computation steps (as C-B1's training data); each update draws one step count and a
batch of problems with it. Steps = the written reasoning split at spaces ("a=17." "b=17+25=42." ...); answer = value.
Optimizer: AdamW betas 0.9/0.95, lr 5e-4, clip 1.0, 5% warm-up, cosine to 0.15x; lambda_J ramp over 3000 updates.
Changes after the first attempt (SJH-c1-s0: question lost its cuts, byte level wrecked; Gemini reviewer's fixes,
logs/neon/review_g.md), applied to both modes so the comparison stays matched: byte-level LR multiplier 1.0 (not
3.03), weight decay 0.1 on matrices only, H-Net ratio loss by part (question / rest) in the written loss, and in
StepJEPA mode also the ratio loss on the question's cuts in every predictor / readout pass, zero-initialised byte-level
role vectors, and w_cot 3 (balances the three summed StepJEPA passes). After SJH2 (reasoning-text loss doubled,
spiky gradients; logs/neon/review_i.md): weight 0.1 on StepJEPA's decoding losses (rec, pdec, ans). After SJH3
(reasoning-text loss on long packed text doubled, halting spikes; review k): LayerNorm on the halting input, and the
written loss (both modes) is half single problems (32 per update) and half packed training-stream windows (2 x 2048
bytes); the health panel adds bpb and decoder use of the main network on single problems. SJH5 (review m): halting
input scaled to unit length and halting loss weight 0.1; run with compact positions, step embeddings, J 0, alpha_g 0,
decoding-loss weight 0.5 (the from-scratch reproduction's positions; answers read only from predicted latents).
Every --eval_every updates: 200 fixed held-out problems (2-6 steps; not the test set) and the H-Net health panel on web
text and reasoning text. At the end: the 2000 test problems (2-8 steps) and the long set (2-12 steps), once.
usage: python scripts/stepjepa_hnet.py --mode stepjepa --name SJH-c1-s0
Writes runs/<name>/{metrics.jsonl, final.pt, summary.json}.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import latents  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from latents import tasks  # noqa: E402
from latents.coconut import Coconut, score  # noqa: E402
from latents.health import batch_health, question_cut_stats, question_mask  # noqa: E402
from latents.models import lr_multipliers, model_forward, ratio_loss  # noqa: E402
from latents.stepjepa_hnet import HNetStepJEPA  # noqa: E402
from show_cuts import load_any  # noqa: E402
from stepjepa_repro import sj_eval, sj_loss  # noqa: E402

SEP, EOS = 254, 10


class _Dec:
    @staticmethod
    def decode(ids):
        return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", "replace")


class ByteTok:
    """The repro script's tokenizer interface over bytes: BOS = 254 (the document separator), <eos> = newline."""
    bos, eos, t = SEP, EOS, _Dec()

    @staticmethod
    def ids(s):
        return list(s.encode())

    @staticmethod
    def pad(seqs, dev):
        L = max(len(s) for s in seqs)
        x = torch.zeros(len(seqs), L, dtype=torch.long)
        v = torch.zeros(len(seqs), L, dtype=torch.bool)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
            v[i, :len(s)] = True
        return x.to(dev), v.to(dev)


def ex(p):
    return dict(q=p["q"], steps=p["cot"].split(), a=str(p["value"]), p=p)


TRAIN_U8 = None


def packed_windows(rng, n, L, dev):
    """n random L-byte windows of the packed training stream (many problems in a row, starting mid-document)."""
    global TRAIN_U8
    if TRAIN_U8 is None:
        TRAIN_U8 = np.memmap(ROOT / "data/task_arith/train.u8", dtype=np.uint8, mode="r")
    st = [rng.randrange(0, len(TRAIN_U8) - L - 1) for _ in range(n)]
    return torch.from_numpy(np.stack([TRAIN_U8[s:s + L + 1].astype(np.int64) for s in st])).to(dev)


def packed_loss(m, mc, w):
    """Next-byte loss on packed windows w (n, L+1), with the ratio loss by part (questions / rest)."""
    x, y = w[:, :-1], w[:, 1:]
    out = model_forward(m, x, mc)
    ce = F.cross_entropy(out.logits.float().flatten(0, 1), y.flatten())
    q = question_mask(x).flatten()
    rl = 0.5 * (ratio_loss(out.bpred[0], mc["N"], keep=q) + ratio_loss(out.bpred[0], mc["N"], keep=~q))
    return ce, rl


def cot_loss(m, mc, exs, dev, packed=None):
    """Ordinary written-reasoning loss: next byte over SEP + question + reasoning + answer, plus the H-Net ratio loss.
    packed (n, L+1): also train on packed windows of the training stream; single problems and windows then count
    half each (review k: keeps the H-Net's ability on long text, which single short sequences alone wore away)."""
    if packed is not None:
        l1, s1 = cot_loss(m, mc, exs, dev)
        ce, rl = packed_loss(m, mc, packed)
        return 0.5 * l1 + 0.5 * (ce + mc["alpha"] * rl), {**s1, "packed_ce": float(ce), "packed_ratio": float(rl)}
    docs = [bytes([SEP]) + tasks.document(e["p"]) for e in exs]
    L = (max(len(d) for d in docs) + 63) // 64 * 64
    x = torch.zeros(len(docs), L, dtype=torch.long, device=dev)
    v = torch.zeros(len(docs), L, dtype=torch.bool, device=dev)
    for i, d in enumerate(docs):
        x[i, :len(d)] = torch.tensor(list(d), device=dev)
        v[i, :len(d)] = True
    q = torch.zeros_like(v)
    for i, e in enumerate(exs):
        q[i, 1:1 + len(e["q"].encode())] = True  # the question's bytes, separator excluded (as health.question_mask)
    out = model_forward(m, x, mc)
    on = v[:, 1:]
    ce = F.cross_entropy(out.logits[:, :-1].float().flatten(0, 1), x[:, 1:].flatten(), reduction="none").view_as(on)
    ce = (ce * on).sum() / on.sum()
    # ratio loss by part (question, rest), so cuts cannot move from the question to the reasoning (as coconut --ratio parts)
    rl = 0.5 * (ratio_loss(out.bpred[0], mc["N"], keep=q.flatten())
                + ratio_loss(out.bpred[0], mc["N"], keep=(v & ~q).flatten()))
    return ce + mc["alpha"] * rl, {"cot_ce": float(ce), "ratio": float(rl)}


@torch.no_grad()
def health(m, mc, dev, n=16, L=2048):
    """The H-Net health panel on web text and on reasoning text (same windows every time)."""
    res = {}
    for tag, path in (("web", ROOT / "data/fwe/val.u8"), ("reason", ROOT / "data/task_arith/val.u8")):
        data = np.memmap(path, dtype=np.uint8, mode="r")
        g = np.random.default_rng(0)
        st = g.integers(0, len(data) - L - 1, n)
        w = torch.from_numpy(np.stack([data[s:s + L + 1].astype(np.int64) for s in st])).to(dev)
        x, y = w[:, :-1], w[:, 1:]
        out = model_forward(m, x, mc)
        ce = F.cross_entropy(out.logits.float().flatten(0, 1), y.flatten())
        res[f"{tag}_bpb"] = float(ce) / math.log(2)
        res[f"{tag}_cut_rate"] = float(out.bpred[0].boundary_mask.float().mean())
        p = out.bpred[0].boundary_prob[..., -1].float()
        res[f"{tag}_p_mid"] = float(((p > 0.1) & (p < 0.9)).float().mean())
        for k, v in batch_health(m, x, y, mc).items():
            res[f"{tag}_{k}"] = v
        if tag == "reason":
            res.update({f"reason_{k}": v for k, v in question_cut_stats(x, out).items()})
    # single problems, each starting with the separator (the shape of the task itself): bpb and decoder use of the
    # main network (swap: loss increase when chunks get another chunk's main-network output)
    trng = random.Random(777)
    docs = [bytes([SEP]) + tasks.document(tasks.problem(trng, 2 + i % 5)) for i in range(64)]
    Ls = (max(len(d) for d in docs) + 63) // 64 * 64
    x = torch.zeros(len(docs), Ls, dtype=torch.long, device=dev)
    v = torch.zeros(len(docs), Ls, dtype=torch.bool, device=dev)
    for i, d in enumerate(docs):
        x[i, :len(d)] = torch.tensor(list(d), device=dev)
        v[i, :len(d)] = True
    on = v[:, 1:]

    def ce_of(o):
        c = F.cross_entropy(o.logits[:, :-1].float().flatten(0, 1), x[:, 1:].flatten(), reduction="none").view_as(on)
        return float((c * on).sum() / on.sum())
    c0 = ce_of(model_forward(m, x, mc))
    res["single_bpb"] = c0 / math.log(2)
    res["single_swap_nats"] = ce_of(model_forward(m, x, mc, extra_opts={"z_perm": 1234})) - c0
    return res


def eval_sj(sj, tk, probs, a, t_max=None):
    """sj_eval per step count (it needs one count per batch); accuracy overall and by steps."""
    by, tot, ms, extra = {}, 0, [], {}
    a2 = argparse.Namespace(**vars(a))
    if t_max:
        a2.t_max = t_max
    groups = {}
    for p in probs:
        groups.setdefault(p["steps"], []).append(ex(p))
    for s, g in sorted(groups.items()):
        r = sj_eval(sj, tk, g, a2, bs=100, detail=(s == 4))
        by[s] = r["acc"]
        tot += r["acc"] * len(g)
        ms.append(r["mean_steps"] - (s + 1))  # predicted minus true number of steps
        if s == 4:
            extra = {k: r[k] for k in ("gold_rank_pr", "pred_rank_pr", "step_decode_exact")}
    return {"acc": tot / len(probs), "by_steps": by, "mean_extra_steps": float(np.mean(ms)), **extra}


def eval_cot(m, mc, probs, bs=200):
    co = Coconut(m, mc)
    outs = []
    for i in range(0, len(probs), bs):
        outs += co.answer(probs[i:i + bs], stage=0, max_new=400)
    r = score(probs, outs)
    return {"acc": r["acc"], "by_steps": r["by_steps"], "bytes_written": r["mean_bytes_written"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stepjepa", "cot"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", default="runs/C-B1-plain-cot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--micro_batch", type=int, default=0, help="gradient accumulation in micro-batches of this many problems (0: whole batch)")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup_frac", type=float, default=0.05)
    ap.add_argument("--floor", type=float, default=0.15)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--M", type=int, default=2)
    ap.add_argument("--J", type=int, default=32)
    ap.add_argument("--s_ro", type=int, default=3)
    ap.add_argument("--p_ro", type=float, default=0.35)
    ap.add_argument("--p_drop", type=float, default=0.0)
    ap.add_argument("--alpha_g", type=float, default=0.5)
    ap.add_argument("--w_cot", type=float, default=3.0, help="paper default 1; 3 balances the 3 summed StepJEPA passes (review g)")
    ap.add_argument("--w_byte_sj", type=float, default=0.1,
                    help="weight on StepJEPA's decoding losses (rec, pdec, ans); paper 1; 0.1 after SJH2 (review i)")
    ap.add_argument("--packed", type=int, default=2, help="packed training-stream windows per update in the written loss (0: single problems only)")
    ap.add_argument("--packed_len", type=int, default=2048)
    ap.add_argument("--w_done", type=float, default=0.1, help="weight on the halting loss (paper 1; review m)")
    ap.add_argument("--byte_mult", type=float, default=1.0, help="LR multiplier of the byte level (C-B1 pretraining used 3.03)")
    ap.add_argument("--q_ratio", type=int, default=1, help="H-Net ratio loss on the question's cuts in every predictor/readout pass")
    ap.add_argument("--lambda_ramp", type=int, default=3000)
    ap.add_argument("--w_sig", type=float, default=1.0)
    ap.add_argument("--sig_pred", type=int, default=1)
    ap.add_argument("--t_max", type=int, default=12)
    ap.add_argument("--positions", choices=["compact", "shared"], default="shared")
    ap.add_argument("--step_emb", type=int, default=0)
    ap.add_argument("--Ls", type=int, default=16)
    ap.add_argument("--La", type=int, default=4)
    ap.add_argument("--train_steps", default="2,6")
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--no_test", action="store_true", help="smoke tests: skip the test sets")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = "cuda"
    cfg, m, _ = load_any(a.init, dev)
    mc = cfg["model"]
    m.train()
    tk = ByteTok()
    sj = HNetStepJEPA(m, K=a.K, M=a.M, J=a.J, positions=a.positions, step_emb=bool(a.step_emb),
                      max_steps=max(a.t_max, 16), N=mc["N"] if a.q_ratio else None).to(dev) \
        if a.mode == "stepjepa" else None
    # per-stage LR multipliers of the H-Net (byte level x3.03, main network x0.96); new StepJEPA parameters x1
    mults = lr_multipliers(mc)  # [byte level, main network]; the byte level uses --byte_mult instead
    byte_mods = ("embeddings", "lm_head", "backbone.encoder", "backbone.routing_module", "backbone.residual_proj",
                 "backbone.decoder", "dec_emb")
    # weight decay on matrices only; 1-D parameters and embeddings (byte embeddings, role vectors) undecayed (models.py)
    groups = []
    for ps, mult in (([(n, p) for n, p in m.named_parameters() if n.startswith(byte_mods)], a.byte_mult),
                     ([(n, p) for n, p in m.named_parameters() if not n.startswith(byte_mods)], mults[1]),
                     ([(n, p) for n, p in sj.named_parameters() if not n.startswith("m.")] if sj is not None else [], 1.0)):
        dec = [p for n, p in ps if p.ndim >= 2 and "embeddings" not in n and "step_emb" not in n]
        nod = [p for n, p in ps if not (p.ndim >= 2 and "embeddings" not in n and "step_emb" not in n)]
        groups += [{"params": dec, "lr_mult": mult, "weight_decay": a.wd}, {"params": nod, "lr_mult": mult, "weight_decay": 0.0}]
    groups = [g for g in groups if g["params"]]
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95))
    warm = int(a.warmup_frac * a.steps)
    lo, hi = (int(v) for v in a.train_steps.split(","))
    vrng = random.Random(12345)  # fixed held-out problems (the test file uses seed 1, training draws seed --seed)
    valid = [tasks.problem(vrng, lo + i % (hi - lo + 1)) for i in range(200)]
    run = ROOT / "runs" / a.name
    run.mkdir(parents=True, exist_ok=True)
    log = open(run / "metrics.jsonl", "w")
    ac = dict(device_type="cuda", dtype=torch.bfloat16)
    params = [p for g in groups for p in g["params"]]

    def evaluate(step):
        (sj or m).eval()
        with torch.no_grad(), torch.autocast(**ac):
            r = {"step": step, "health": health(m, mc, dev)}
            r["valid"] = eval_sj(sj, tk, valid, a) if sj is not None else eval_cot(m, mc, valid)
        (sj or m).train()
        print("EVAL", json.dumps(r), flush=True)
        log.write(json.dumps(r) + "\n")
        log.flush()
        return r

    evaluate(0)
    t0 = time.time()
    for step in range(a.steps):
        fr = (step + 1) / warm if step < warm else \
            a.floor + (1 - a.floor) * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, a.steps - warm)))
        for g in opt.param_groups:
            g["lr"] = a.lr * fr * g["lr_mult"]
        n_st = rng.randint(lo, hi)
        exs = [ex(tasks.problem(rng, n_st)) for _ in range(a.batch)]
        pk = packed_windows(rng, a.packed, a.packed_len, dev) if a.packed else None
        # gradient accumulation (--micro_batch): the packed-window part of the written loss once, then the problems
        # in equal micro-batches; identical in expectation and in value to one pass over the whole batch
        n_mb = max(1, a.batch // a.micro_batch) if a.micro_batch else 1
        half = exs[:a.batch // 2] if a.packed else exs
        wc = a.w_cot if sj is not None else 1.0
        fs = 0.5 if a.packed else 1.0
        opt.zero_grad(set_to_none=True)
        st, total = {}, 0.0
        if pk is not None and wc > 0:
            with torch.autocast(**ac):
                ce, rl = packed_loss(m, mc, pk)
                lp = wc * (1 - fs) * (ce + mc["alpha"] * rl)
            lp.backward()
            st.update(packed_ce=float(ce), packed_ratio=float(rl))
            total += float(lp)
        for i in range(n_mb):
            part, hpart = exs[i::n_mb], half[i::n_mb]
            with torch.autocast(**ac):
                lm = 0.0
                if sj is not None:
                    sj.ratio_terms = []
                    ls, s1 = sj_loss(sj, tk, part, a, step, a.steps)
                    st.update(s1)
                    lm = ls
                    if sj.ratio_terms:
                        rq = torch.stack(sj.ratio_terms).mean()
                        lm = lm + mc["alpha"] * rq
                        st["ratio_q"] = float(rq)
                    sj.ratio_terms = []
                if wc > 0:
                    lc, sc = cot_loss(m, mc, hpart, dev)
                    lm = lm + wc * fs * lc
                    st.update(sc)
            (lm / n_mb).backward()
            total += float(lm) / n_mb
        loss = torch.tensor(total)
        gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
        if torch.isfinite(gn):
            opt.step()
        if step % 50 == 0:
            r = {"step": step, "loss": float(loss), "grad_norm": float(gn), "n_steps": n_st, **st,
                 "min": (time.time() - t0) / 60}
            print(json.dumps(r), flush=True)
            log.write(json.dumps(r) + "\n")
            log.flush()
        if (step + 1) % a.eval_every == 0 and step + 1 < a.steps:
            evaluate(step + 1)
    final = evaluate(a.steps)
    torch.save({"cfg": cfg, "model": m.state_dict(), "sj": sj.state_dict() if sj is not None else None,
                "args": vars(a)}, run / "final.pt")
    # test sets, once, at the end
    (sj or m).eval()
    res = {"name": a.name, "mode": a.mode, "args": vars(a), "valid": final["valid"], "health": final["health"]}
    for tag, path, tm in (("test", ROOT / "data/task_arith/test.jsonl", a.t_max),
                          ("long", ROOT / "data/task_arith_long/test.jsonl", 16)):
        if a.no_test or not path.exists():
            continue
        probs = [json.loads(l) for l in open(path)]
        with torch.no_grad(), torch.autocast(**ac):
            res[tag] = eval_sj(sj, tk, probs, a, t_max=tm) if sj is not None else eval_cot(m, mc, probs)
        print(tag.upper(), json.dumps(res[tag]), flush=True)
    json.dump(res, open(run / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
