import sys, random, argparse; sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import latents, torch, torch.nn.functional as F
from show_cuts import load_any
from latents import tasks
from latents.stepjepa_hnet import HNetStepJEPA
from stepjepa_hnet import ByteTok, ex, cot_loss
import stepjepa_repro as R
cfg, m, _ = load_any("runs/C-B1-plain-cot", "cuda"); m.train(); mc = cfg["model"]
sj = HNetStepJEPA(m, K=2, M=2, J=32, positions="shared").cuda()
rng = random.Random(0); exs = [ex(tasks.problem(rng, 4)) for _ in range(32)]
tk = ByteTok(); a = argparse.Namespace(Ls=16, La=4, J=32, lambda_ramp=3000, p_ro=0.0, s_ro=3, p_drop=0.0, sig_pred=1, w_sig=1.0, alpha_g=0.5)
B, T, K, d = 32, 5, 2, 256
groups = {"router": [p for n, p in m.named_parameters() if "routing_module" in n],
          "encoder": [p for n, p in m.named_parameters() if "backbone.encoder" in n],
          "main": [p for n, p in m.named_parameters() if "main_network" in n]}
def gn(loss):
    gs = torch.autograd.grad(loss, [p for g in groups.values() for p in g], retain_graph=True, allow_unused=True)
    out, i = {}, 0
    for k, g in groups.items():
        out[k] = sum(float(x.float().pow(2).sum()) for x in gs[i:i+len(g)] if x is not None) ** .5; i += len(g)
    return out
with torch.autocast("cuda", dtype=torch.bfloat16):
    x, xv, st, sv, sc, ans = R.batch_tensors(tk, exs, "cuda", 16, 4)
    z = sj.encode(st, sv).view(B, T + 1, K, d); tgt = z[:, 1:].detach()
    zt, dt, _ = sj.predict(x, xv, z[:, :T], torch.zeros(B, dtype=torch.long, device="cuda"))
    scv = sc.view(B, T + 1, -1)[:, 1:].reshape(B * T, -1)
    terms = {
      "jepa (x1, full weight)": (zt.float() - tgt.float()).pow(2).mean(),
      "decode from predicted": sj.decode_loss(zt.reshape(B * T, K, d), scv),
      "decode from gold (rec)": sj.decode_loss(z.reshape(B * (T + 1), K, d), sc),
      "answer readout": F.cross_entropy(sj.readout_logits(x, xv, zt, ans).float().flatten(0, 1), ans.flatten()),
      "sigreg": R.sigreg(z),
      "written reasoning": cot_loss(m, mc, exs, "cuda")[0],
    }
    for k, v in terms.items():
        print(f"{k:24s} loss {float(v):7.3f}  grad norm " + "  ".join(f"{g} {n:8.3f}" for g, n in gn(v).items()))
