"""Reproduce StepJEPA's 19M from-scratch ProntoQA result (arXiv 2611.40377 Table 1: StepJEPA 98.6 +- 2.5 over 5 seeds,
explicit CoT 49.3 +- 1.5) with latents/stepjepa_tf.py, before porting the recipe to the H-Net.

Data: Coconut's ProntoQA (9000 train / 200 valid / 800 test, 6 steps each; HF fengyang0317/prontoqa, the split the
paper uses). Tokenizer: Llama-2 (32000; hf-internal-testing/llama-tokenizer), as SMDM's 19M model.
  --mode stepjepa   the paper's recipe with its 19M from-scratch ProntoQA row of Table 16 (Appendix E): lr 5e-4,
                    weight decay 0.05 on all parameters, 60 epochs, AdamW beta2 0.999, clip 2.0, dropout 0.1 (off in
                    the step encoder), K 2, M 1, S_ro 2, p_ro 0, w_cot 0, alpha_g 0, p_drop 0.5, learned step-index
                    embeddings ("abs. emb."), J 0, compact RoPE, SIGReg on gold latents only, step canvas 32, answer
                    canvas 8 (losses over every canvas position, <eos> padding), lambda_J ramp over 3000 updates,
                    cosine to 0.15x, effective batch 128 (here 4 x 32 accumulated; 128 at once does not fit in 80 GB)
  --mode cot        explicit CoT baseline: the same model from scratch on question + steps + answer, loss after the
                    question, greedy decoding; same optimizer settings
ASSUMED (not in the paper): 100 warm-up updates, betas[0] 0.9, T_max 12. The first version of this script used the
paper's general defaults instead of the ProntoQA row (found by the Gemini reviewer, 2026-12-10); runs before that
are not reproductions.
Each epoch: validation accuracy (200); the best-validation checkpoint is scored on test (800), as in the paper.
Also logged for StepJEPA: halting steps, step-decoding exact match, and the effective rank of gold / predicted step
latents (participation ratio, entropy rank) at every eval.
usage: python scripts/stepjepa_repro.py --mode stepjepa --name SJ2-pronto-s0 [--seed 0] [--epochs 60]
Writes runs/<name>/{metrics.jsonl, best.pt, summary.json}.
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
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from latents.stepjepa_tf import StepJEPA, TinyLlama, causal_mask, sigreg  # noqa: E402

DATA = ROOT / "data/prontoqa_cand/fengyang0317/data"
S0 = "start ."


def load(split):
    f = {"train": "train", "valid": "validation", "test": "test"}[split]
    df = pd.read_parquet(DATA / f"{f}-00000-of-00001.parquet")
    return [dict(q=r.question, steps=[str(s) for s in r.steps], a=str(r.answer)) for r in df.itertuples()]


class Tok:
    def __init__(self):
        self.t = AutoTokenizer.from_pretrained("hf-internal-testing/llama-tokenizer")
        self.bos, self.eos = self.t.bos_token_id, self.t.eos_token_id

    def ids(self, s):
        return self.t(s, add_special_tokens=False).input_ids

    def pad(self, seqs, dev):
        L = max(len(s) for s in seqs)
        x = torch.zeros(len(seqs), L, dtype=torch.long)
        v = torch.zeros(len(seqs), L, dtype=torch.bool)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s)
            v[i, :len(s)] = True
        return x.to(dev), v.to(dev)


def participation(x):
    x = x.float().reshape(-1, x.shape[-1])
    x = x - x.mean(0)
    ev = torch.linalg.eigvalsh(x.T.double() @ x.double() / max(x.shape[0] - 1, 1)).clamp(min=0)
    p = ev / ev.sum()
    return float(ev.sum() ** 2 / (ev.pow(2).sum() + 1e-12)), float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum()))


# ---------------------------------------------------------------------------------------------------------- StepJEPA
def canvas(ids, width, eos):
    """The paper's fixed canvas: tokens, then <eos>, padded with <eos> to `width` (at least one <eos> kept)."""
    ids = ids[: width - 1]
    return ids + [eos] * (width - len(ids))


def batch_tensors(tk, exs, dev, Ls=32, La=8):
    """x / xv: question; st / sv: encoder input per step (BOS + step, s_0 first; B * (T+1) rows); sc: decoder canvas
    per step (B * (T+1), Ls); ans: answer canvas (B, La)."""
    x, xv = tk.pad([[tk.bos] + tk.ids(e["q"]) for e in exs], dev)
    texts = [s for e in exs for s in [S0] + e["steps"]]
    st, sv = tk.pad([[tk.bos] + tk.ids(s) for s in texts], dev)
    sc = torch.tensor([canvas(tk.ids(s), Ls, tk.eos) for s in texts], device=dev)
    ans = torch.tensor([canvas(tk.ids(e["a"]), La, tk.eos) for e in exs], device=dev)
    return x, xv, st, sv, sc, ans


def sj_loss(sj, tk, exs, a, step, total_steps):
    dev = next(sj.parameters()).device
    B, T = len(exs), len(exs[0]["steps"])
    assert all(len(e["steps"]) == T for e in exs)
    x, xv, st, sv, sc, ans = batch_tensors(tk, exs, dev, a.Ls, a.La)
    K, d = sj.K, sj.d
    z = sj.encode(st, sv).view(B, T + 1, K, d)  # gold, with gradient (context inputs keep encoder gradients)
    tgt = z[:, 1:].detach()  # stop-gradient JEPA target (paper)
    delta = torch.randint(0, sj.J + 1, (B,), device=dev)
    lam = min(1.0, (step + 1) / a.lambda_ramp)
    p_ro = a.p_ro * min(1.0, step / max(1, total_steps / 2))
    y_done = torch.zeros(B, T, device=dev)
    y_done[:, -1] = 1.0
    scv = sc.view(B, T + 1, -1)[:, 1:].reshape(B * T, -1)

    ag = float(getattr(a, "alpha_g", 0.0))

    def terms(zhat, done, base=False):
        l_j = (zhat.float() - tgt.float()).pow(2).mean()
        l_pdec = sj.decode_loss(zhat.reshape(B * T, K, d), scv)
        l_done = F.binary_cross_entropy_with_logits(done.float(), y_done)
        logits = sj.readout_logits(x, xv, zhat, ans, p_drop=a.p_drop)
        l_ans = F.cross_entropy(logits.float().flatten(0, 1), ans.flatten())
        if base and ag > 0:  # gold-readout mixing, base pass only: (1 - a_g) CE(R(x, zhat)) + a_g CE(R(x, z))
            lg_g = sj.readout_logits(x, xv, z[:, 1:], ans, p_drop=a.p_drop)
            l_ans = (1 - ag) * l_ans + ag * F.cross_entropy(lg_g.float().flatten(0, 1), ans.flatten())
        return l_j, l_pdec, l_done, l_ans

    # teacher-forced pass
    zt, dt, _ = sj.predict(x, xv, z[:, :T], delta)
    passes = {"tf": terms(zt, dt, base=True)}
    # self-rollouts: context = previous pass's predictions (z_0 gold), gradients through
    zr = zt
    for _ in range(a.s_ro - 1):
        ctx = torch.cat((z[:, :1], zr[:, :T - 1]), 1)
        zr, dr, _ = sj.predict(x, xv, ctx, delta)
    passes["ro"] = terms(zr, dr)
    # scheduled sampling: each context latent is the detached teacher-forced prediction with probability p_ro
    if p_ro > 0:
        use = (torch.rand(B, T - 1, 1, 1, device=dev) < p_ro)
        mixed = torch.where(use, zt[:, :T - 1].detach(), z[:, 1:T])
        zs, ds, _ = sj.predict(x, xv, torch.cat((z[:, :1], mixed), 1), delta)
        passes["ss"] = terms(zs, ds)
    l_rec = sj.decode_loss(z.reshape(B * (T + 1), K, d), sc)
    # SIGReg on gold z only (the 19M ProntoQA row: "no L_SIGReg(zhat)"); --sig_pred 1: also teacher-forced and rollout
    l_sig = (sigreg(z) + sigreg(zt) + sigreg(zr)) / 3 if a.sig_pred else sigreg(z)
    wb = float(getattr(a, "w_byte_sj", 1.0))  # weight on the decoding losses (rec, pdec, ans); 1 = the paper
    total = a.w_sig * l_sig + wb * l_rec
    for l_j, l_pdec, l_done, l_ans in passes.values():
        total = total + lam * l_j + wb * (l_pdec + l_ans) + float(getattr(a, "w_done", 1.0)) * l_done
    stats = {"jepa_tf": passes["tf"][0], "jepa_ro": passes["ro"][0], "pdec_tf": passes["tf"][1], "rec": l_rec,
             "done_tf": passes["tf"][2], "ans_tf": passes["tf"][3], "ans_ro": passes["ro"][3], "sigreg": l_sig,
             "lambda_J": lam, "p_ro": p_ro}
    return total, {k: float(v) for k, v in stats.items()}


@torch.no_grad()
def sj_eval(sj, tk, exs, a, bs=100, detail=False):
    dev = next(sj.parameters()).device
    right, nsteps, dec_ok, dec_n = 0, [], 0, 0
    gold_all, pred_all = [], []
    for i in range(0, len(exs), bs):
        ch = exs[i:i + bs]
        B = len(ch)
        x, xv, st, sv, _, _ = batch_tensors(tk, ch, dev, a.Ls, a.La)
        T = len(ch[0]["steps"])
        z = sj.encode(st, sv).view(B, T + 1, sj.K, sj.d)
        gold_all.append(z[:, 1:].reshape(-1, sj.d).float())
        ctx = z[:, :1]
        zs, stopped = [], torch.full((B,), -1, dtype=torch.long, device=dev)
        delta = torch.zeros(B, dtype=torch.long, device=dev)
        for t in range(a.t_max):
            zhat, done, _ = sj.predict(x, xv, ctx, delta)
            zt = zhat[:, -1:]
            zs.append(zt)
            stop = (torch.sigmoid(done[:, -1]) > 0.5) & (stopped < 0)
            stopped[stop] = t + 1
            if bool((stopped > 0).all()):
                break
            ctx = torch.cat((ctx, zt), 1)
        stopped[stopped < 0] = len(zs)
        zall = torch.cat(zs, 1)  # (B, n, K, d)
        pred_all.append(zall[:, :min(T, zall.shape[1])].reshape(-1, sj.d).float())
        # readout per row with its own number of steps (greedy over the answer canvas, cut at the first <eos>)
        for n in stopped.unique().tolist():
            rows = torch.nonzero(stopped == n).flatten()
            zz = zall[rows, :n]
            out = torch.zeros(len(rows), 0, dtype=torch.long, device=dev)
            for _ in range(a.La):
                lg = sj.readout_logits(x[rows], xv[rows], zz, torch.cat((out, out.new_zeros(len(rows), 1)), 1))
                out = torch.cat((out, lg[:, -1].argmax(-1, keepdim=True)), 1)
                if bool((out == tk.eos).any(1).all()):
                    break
            for r, o in zip(rows.tolist(), out.tolist()):
                o = o[: o.index(tk.eos)] if tk.eos in o else o
                right += tk.t.decode(o).strip() == ch[r]["a"]
        nsteps += stopped.tolist()
        if detail:  # decode predicted steps (first min(T, n)) and compare with the gold text
            n = min(T, zall.shape[1])
            gen = sj.decode_greedy(zall[:, :n].reshape(B * n, sj.K, sj.d), max_len=a.Ls, eos=tk.eos)
            for j, g in enumerate(gen.tolist()):
                b, t = divmod(j, n)
                g = g[: g.index(tk.eos)] if tk.eos in g else g
                ok = tk.t.decode(g).strip() == ch[b]["steps"][t].strip()
                dec_ok += ok
                dec_n += 1
    g_pr, g_er = participation(torch.cat(gold_all))
    p_pr, p_er = participation(torch.cat(pred_all))
    r = {"acc": right / len(exs), "mean_steps": float(np.mean(nsteps)), "gold_rank_pr": g_pr, "gold_rank_erank": g_er,
         "pred_rank_pr": p_pr, "pred_rank_erank": p_er}
    if detail:
        r["step_decode_exact"] = dec_ok / max(dec_n, 1)
    return r


# ---------------------------------------------------------------------------------------------------------- CoT
def cot_text(e):
    return " ".join(e["steps"]) + " ### " + e["a"]


def cot_loss(f, tk, exs):
    dev = f.emb.weight.device
    seqs, qlen = [], []
    for e in exs:
        q = [tk.bos] + tk.ids(e["q"])
        seqs.append(q + tk.ids(cot_text(e)) + [tk.eos])
        qlen.append(len(q))
    x, v = tk.pad(seqs, dev)
    pos = torch.arange(x.shape[1], device=dev)[None].expand(x.shape[0], -1)
    lg = f.head(f.states(f.emb(x), pos, causal_mask(v)))[:, :-1]
    on = v[:, 1:] & (pos[:, 1:] >= torch.tensor(qlen, device=dev)[:, None])
    ce = F.cross_entropy(lg.float().flatten(0, 1), x[:, 1:].flatten(), reduction="none").view_as(on)
    loss = (ce * on).sum() / on.sum()
    return loss, {"ce": float(loss)}


@torch.no_grad()
def cot_eval(f, tk, exs, a, bs=100, max_new=160):
    dev = f.emb.weight.device
    right = 0
    for i in range(0, len(exs), bs):
        ch = exs[i:i + bs]
        seqs = [[tk.bos] + tk.ids(e["q"]) for e in ch]
        start = [len(s) for s in seqs]
        done = [False] * len(ch)
        for _ in range(max_new):  # left-pad so the last column is each row's next position
            L = max(len(s) for s in seqs)
            x = torch.zeros(len(seqs), L, dtype=torch.long, device=dev)
            v = torch.zeros(len(seqs), L, dtype=torch.bool, device=dev)
            pos = torch.zeros(len(seqs), L, dtype=torch.long, device=dev)
            for j, s in enumerate(seqs):
                x[j, L - len(s):] = torch.tensor(s, device=dev)
                v[j, L - len(s):] = True
                pos[j, L - len(s):] = torch.arange(len(s), device=dev)
            m = causal_mask(v)
            nxt = f.head(f.states(f.emb(x), pos, m)[:, -1]).argmax(-1).tolist()
            for j in range(len(seqs)):
                if not done[j]:
                    seqs[j].append(nxt[j])
                    done[j] = nxt[j] == tk.eos
            if all(done):
                break
        for j, e in enumerate(ch):
            txt = tk.t.decode([t for t in seqs[j][start[j]:] if t != tk.eos])
            ans = txt.split("###")[-1].strip().split()[:1] if "###" in txt else []
            right += bool(ans) and ans[0] == e["a"]
    return {"acc": right / len(exs)}


# ---------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["stepjepa", "cot"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--micro", type=int, default=32, help="micro-batch (gradient accumulation up to --batch)")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--floor", type=float, default=0.15)
    ap.add_argument("--clip", type=float, default=2.0)
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--M", type=int, default=1)
    ap.add_argument("--J", type=int, default=0)
    ap.add_argument("--s_ro", type=int, default=2)
    ap.add_argument("--p_ro", type=float, default=0.0)
    ap.add_argument("--p_drop", type=float, default=0.5)
    ap.add_argument("--lambda_ramp", type=int, default=3000)
    ap.add_argument("--w_sig", type=float, default=1.0)
    ap.add_argument("--t_max", type=int, default=12)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--positions", choices=["compact", "shared"], default="compact")
    ap.add_argument("--step_emb", type=int, default=1)
    ap.add_argument("--sig_pred", type=int, default=0, help="1: SIGReg also on predicted latents")
    ap.add_argument("--Ls", type=int, default=32, help="step canvas width")
    ap.add_argument("--La", type=int, default=8, help="answer canvas width")
    ap.add_argument("--eval_every", type=int, default=1, help="epochs")
    ap.add_argument("--limit", type=int, default=0, help="debug: train examples")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = "cuda"
    tk = Tok()
    train, valid, test = load("train"), load("valid"), load("test")
    if a.limit:
        train = train[: a.limit]
    f = TinyLlama(dropout=a.dropout).to(dev)
    model = StepJEPA(f, K=a.K, M=a.M, J=a.J, positions=a.positions, step_emb=bool(a.step_emb),
                     max_steps=max(a.t_max, 16)).to(dev) \
        if a.mode == "stepjepa" else f
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    other = [p for n, p in model.named_parameters() if p.dim() < 2]
    # the paper: "All StepJEPA variants apply weight decay to all parameters"
    groups = [{"params": decay + other, "weight_decay": a.wd}] if a.mode == "stepjepa" else \
        [{"params": decay, "weight_decay": a.wd}, {"params": other, "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, a.beta2))
    per_epoch = math.ceil(len(train) / a.batch)
    total = per_epoch * a.epochs
    run = ROOT / "runs" / a.name
    run.mkdir(parents=True, exist_ok=True)
    log = open(run / "metrics.jsonl", "w")
    n_non_emb = sum(p.numel() for n, p in f.named_parameters() if not n.startswith(("emb", "head")))
    print(f"{a.mode}: backbone {n_non_emb / 1e6:.1f}M non-embedding, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M "
          f"total; {per_epoch} updates/epoch, {total} updates", flush=True)
    ac = dict(device_type="cuda", dtype=torch.bfloat16)
    best, step, t0 = -1.0, 0, time.time()
    rng = random.Random(a.seed)
    for ep in range(a.epochs):
        model.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        for i in range(0, len(order), a.batch):
            exs = [train[j] for j in order[i:i + a.batch]]
            fr = (step + 1) / a.warmup if step < a.warmup else \
                a.floor + (1 - a.floor) * 0.5 * (1 + math.cos(math.pi * (step - a.warmup) / max(1, total - a.warmup)))
            for g in opt.param_groups:
                g["lr"] = a.lr * fr
            for mi in range(0, len(exs), a.micro):
                with torch.autocast(**ac):
                    part = exs[mi:mi + a.micro]
                    loss, st = sj_loss(model, tk, part, a, step, total) if a.mode == "stepjepa" else cot_loss(f, tk, part)
                (loss * len(part) / len(exs)).backward()  # every example weighs the same
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            if torch.isfinite(gn):
                opt.step()
            opt.zero_grad(set_to_none=True)
            if step % 50 == 0:
                rec = {"step": step, "epoch": ep, "loss": float(loss), "grad_norm": float(gn), **st,
                       "min": (time.time() - t0) / 60}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps(rec), flush=True)
            step += 1
        if (ep + 1) % a.eval_every == 0 or ep == a.epochs - 1:
            model.eval()
            with torch.autocast(**ac):
                ev = sj_eval(model, tk, valid, a) if a.mode == "stepjepa" else cot_eval(f, tk, valid, a)
            rec = {"step": step, "epoch": ep + 1, "valid": ev, "min": (time.time() - t0) / 60}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print("EVAL", json.dumps(rec), flush=True)
            if ev["acc"] > best:
                best = ev["acc"]
                torch.save({"model": model.state_dict(), "args": vars(a), "epoch": ep + 1}, run / "best.pt")
    ck = torch.load(run / "best.pt", map_location=dev)
    model.load_state_dict(ck["model"])
    model.eval()
    with torch.autocast(**ac):
        te = sj_eval(model, tk, test, a, detail=True) if a.mode == "stepjepa" else cot_eval(f, tk, test, a)
    summ = {"name": a.name, "mode": a.mode, "best_valid": best, "best_epoch": ck["epoch"], "test": te,
            "args": vars(a), "min": (time.time() - t0) / 60}
    json.dump(summ, open(run / "summary.json", "w"), indent=1)
    print("TEST", json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
