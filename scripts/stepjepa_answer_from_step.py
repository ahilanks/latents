"""Zero-training check on a saved StepJEPA H-Net: the answer read from the text of the LAST predicted step
(decoded by D: "d=26-40=86." -> 86) vs the answer readout R, teacher-forced and closed-loop, on the 200 held-out
problems (2-6 steps) and on the test file. usage: python scripts/stepjepa_answer_from_step.py runs/SJH3-c1-s0"""
import json, random, sys
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
import torch
import latents  # noqa: F401
from latents import tasks
from latents.models import build_model
from latents.stepjepa_hnet import HNetStepJEPA
from stepjepa_hnet import ByteTok, ex
from stepjepa_repro import batch_tensors

dev = "cuda"
run = sys.argv[1]
ck = torch.load(f"{run}/final.pt", map_location=dev, weights_only=False)
a = ck["args"]
m = build_model(ck["cfg"]["model"], device=dev)
sj = HNetStepJEPA(m, K=a["K"], M=a["M"], J=a["J"], positions=a["positions"], step_emb=bool(a["step_emb"]),
                  max_steps=max(a["t_max"], 16)).to(dev)
sj.load_state_dict(ck["sj"], strict=False); sj.eval()
tk = ByteTok()


def last_value(txt):
    try:
        return txt.strip().rstrip(".").rsplit("=", 1)[1].strip()
    except IndexError:
        return ""


def run_set(probs, tag):
    groups = {}
    for p in probs:
        groups.setdefault(p["steps"], []).append(ex(p))
    tot = {"tf": 0, "ro": 0}
    by = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s, ch in sorted(groups.items()):
            for i in range(0, len(ch), 100):
                c = ch[i:i + 100]
                B, T = len(c), s + 1
                x, xv, st, sv, _, _ = batch_tensors(tk, c, dev, a["Ls"], a["La"])
                z = sj.encode(st, sv).view(B, T + 1, sj.K, sj.d)
                zero = torch.zeros(B, dtype=torch.long, device=dev)
                ztf, _, _ = sj.predict(x, xv, z[:, :T], zero)
                ctx = z[:, :1]
                for _ in range(T):
                    zh, _, _ = sj.predict(x, xv, ctx, zero)
                    ctx = torch.cat((ctx, zh[:, -1:]), 1)
                zro = ctx[:, 1:]
                for k, zz in (("tf", ztf), ("ro", zro)):
                    out = sj.decode_greedy(zz[:, -1], max_len=a["Ls"], eos=tk.eos).tolist()
                    ok = [last_value(tk.t.decode(o[:o.index(tk.eos)] if tk.eos in o else o)) == e["a"] for o, e in zip(out, c)]
                    tot[k] += sum(ok)
                    by.setdefault(k, {}).setdefault(s, []).extend(ok)
    n = len(probs)
    res = {k: tot[k] / n for k in tot}
    res["by_steps_ro"] = {s: round(sum(v) / len(v), 3) for s, v in sorted(by["ro"].items())}
    print(tag, json.dumps(res), flush=True)
    return res


vrng = random.Random(12345)
run_set([tasks.problem(vrng, 2 + i % 5) for i in range(200)], "valid")
run_set([json.loads(l) for l in open("data/task_arith/test.jsonl")], "test")
