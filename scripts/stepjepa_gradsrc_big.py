import sys, random, argparse; sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import latents, torch, torch.nn.functional as F
from show_cuts import load_any
from latents import tasks
from latents.models import ratio_loss
from latents.stepjepa_hnet import HNetStepJEPA
from stepjepa_hnet import ByteTok, ex, cot_loss, packed_loss, packed_windows
import stepjepa_repro as R
cfg, m, _ = load_any("runs/official/hnet_1stage_L", "cuda"); m.train(); mc = cfg["model"]
sj = HNetStepJEPA(m, K=2, M=2, J=32, positions="shared", N=mc["N"]).cuda()
rng = random.Random(0); exs = [ex(tasks.problem(rng, 4)) for _ in range(8)]
tk = ByteTok()
groups = {"router": [p for n, p in m.named_parameters() if "routing_module" in n],
          "encoder": [p for n, p in m.named_parameters() if "backbone.encoder" in n],
          "main": [p for n, p in m.named_parameters() if "main_network" in n],
          "decoder": [p for n, p in m.named_parameters() if "backbone.decoder" in n or "lm_head" in n],
          "new": sj.new_parameters()}
allp = [p for g in groups.values() for p in g]
def gn(loss):
    gs = torch.autograd.grad(loss, allp, retain_graph=True, allow_unused=True)
    out, i = {}, 0
    for k, g in groups.items():
        out[k] = sum(float(x.float().pow(2).sum()) for x in gs[i:i+len(g)] if x is not None) ** .5; i += len(g)
    return out
B, T, K, d = 8, 5, 2, sj.d
with torch.autocast("cuda", dtype=torch.bfloat16):
    pk = packed_windows(rng, 1, 2048, "cuda")
    ce, rl = packed_loss(m, mc, pk)
    lc, _ = cot_loss(m, mc, exs, "cuda")
    x, xv, st, sv, sc, ans = R.batch_tensors(tk, exs, "cuda", 16, 4)
    z = sj.encode(st, sv).view(B, T + 1, K, d); tgt = z[:, 1:].detach()
    sj.ratio_terms = []
    zt, dt, _ = sj.predict(x, xv, z[:, :T], torch.zeros(B, dtype=torch.long, device="cuda"))
    rq = torch.stack(sj.ratio_terms).mean()
    terms = {"packed ce": ce, "packed ratio": rl, "single written (incl ratio)": lc, "q ratio (P)": rq,
             "jepa": (zt.float() - tgt.float()).pow(2).mean(),
             "done": F.binary_cross_entropy_with_logits(dt.float(), torch.zeros_like(dt.float())),
             "rec": sj.decode_loss(z.reshape(B * (T + 1), K, d), sc),
             "ans": F.cross_entropy(sj.readout_logits(x, xv, zt, ans).float().flatten(0, 1), ans.flatten()),
             "sigreg": R.sigreg(z)}
    for k, v in terms.items():
        print(f"{k:28s} {float(v):8.3f}  " + "  ".join(f"{g} {n:10.3g}" for g, n in gn(v).items()), flush=True)
    print("web cut rate -> N", 1 / 0.212)
