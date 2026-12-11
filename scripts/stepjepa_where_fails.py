"""Neon review p diagnostic: where StepJEPA on the H-Net fails (gold / teacher-forced / rollout latents; step prefix vs result digits)."""
import random, sys, torch
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import latents
from latents import tasks
from latents.models import build_model
from latents.stepjepa_hnet import HNetStepJEPA
from stepjepa_hnet import ByteTok, ex
from stepjepa_repro import batch_tensors

dev = "cuda"
ck = torch.load("runs/SJH3-c1-s0/final.pt", map_location=dev, weights_only=False)
a = ck["args"]
m = build_model(ck["cfg"]["model"], device=dev)
sj = HNetStepJEPA(m, K=a["K"], M=a["M"], J=a["J"], positions=a["positions"],
                  step_emb=bool(a["step_emb"]), max_steps=max(a["t_max"], 16),
                  N=ck["cfg"]["model"]["N"] if a.get("q_ratio") else None).to(dev)
sj.load_state_dict(ck["sj"]); sj.eval()
tk = ByteTok()
vrng = random.Random(12345)
valid = [tasks.problem(vrng, 2 + i % 5) for i in range(200)]

def decode_steps(z):
    S = z.shape[0]
    out = sj.decode_greedy(z, max_len=a["Ls"], eos=tk.eos).tolist()
    return [tk.t.decode(o[:o.index(tk.eos)] if tk.eos in o else o).strip() for o in out]

def readout_acc(x, xv, zz, exs):
    B = len(exs)
    out = torch.zeros(B, 0, dtype=torch.long, device=dev)
    for _ in range(a["La"]):
        lg = sj.readout_logits(x, xv, zz, torch.cat((out, out.new_zeros(B, 1)), 1))
        out = torch.cat((out, lg[:, -1].argmax(-1, keepdim=True)), 1)
        if bool((out == tk.eos).any(1).all()): break
    ok = 0
    for r, o in enumerate(out.tolist()):
        o = o[:o.index(tk.eos)] if tk.eos in o else o
        ok += tk.t.decode(o).strip() == exs[r]["a"]
    return ok

groups = {}
for p in valid: groups.setdefault(p["steps"], []).append(ex(p))
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for s, ch in sorted(groups.items()):
        B, T = len(ch), s + 1
        x, xv, st, sv, _, _ = batch_tensors(tk, ch, dev, a["Ls"], a["La"])
        z = sj.encode(st, sv).view(B, T + 1, sj.K, sj.d)
        ztf, _, _ = sj.predict(x, xv, z[:, :T], torch.zeros(B, dtype=torch.long, device=dev))
        ctx, zs = z[:, :1], []
        for _ in range(T):
            zh, _, _ = sj.predict(x, xv, ctx, torch.zeros(B, dtype=torch.long, device=dev))
            zs.append(zh[:, -1:]); ctx = torch.cat((ctx, zh[:, -1:]), 1)
        zro = torch.cat(zs, 1)
        acc_g = readout_acc(x, xv, z[:, 1:], ch) / B
        acc_tf = readout_acc(x, xv, ztf, ch) / B
        acc_ro = readout_acc(x, xv, zro, ch) / B
        dg = decode_steps(z[:, 1:].reshape(B * T, sj.K, sj.d))
        dtf = decode_steps(ztf.reshape(B * T, sj.K, sj.d))
        dro = decode_steps(zro.reshape(B * T, sj.K, sj.d))
        gold_txt = [st_i for e in ch for st_i in e["steps"]]
        def stats(pred):
            s1 = sum(pred[i*T] == gold_txt[i*T] for i in range(B)) / B
            arith = [(pred[i*T+t], gold_txt[i*T+t]) for i in range(B) for t in range(1, T)]
            ex_a = sum(p == g for p, g in arith) / len(arith)
            pfx = sum(("=" in p and p.rsplit("=", 1)[0] == g.rsplit("=", 1)[0]) for p, g in arith) / len(arith)
            dig = sum(("=" in p and p.rsplit("=", 1)[1] == g.rsplit("=", 1)[1]) for p, g in arith) / len(arith)
            return s1, ex_a, pfx, dig
        print(f"s={s}: R(g/tf/ro)={acc_g:.2f}/{acc_tf:.2f}/{acc_ro:.2f} | "
              f"D_s1/arith/pfx/dig: g={stats(dg)} tf={stats(dtf)} ro={stats(dro)}")
