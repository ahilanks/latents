1. **Recommended next step: `(a)` — run a 1-minute, zero-training diagnostic on the saved [SJH3-c1-s0/final.pt](file:///workspace/latents/runs/SJH3-c1-s0/final.pt) checkpoint before launching any new training or proposing `(d)` (direction change).**
   - **Why `(a)` before `(d)`:** [SJH5-c1-s0.log](file:///workspace/latents/logs/stepjepa/SJH5-c1-s0.log) fixed every stability, position, and readout-shortcut issue (`grad_norm` `2.04–2.88`, all health metrics matching [COTH3-c1-s0.log](file:///workspace/latents/logs/stepjepa/COTH3-c1-s0.log), `compact + step_emb=1 + J=0`, `alpha_g=0.0`), yet stalled at `9.0%` valid (`2`-step `20%` → `6`-step `2.5%`), `ans_tf = 0.34–0.45` (~`1.4` nats over 2 digits ≈ `~25%` even teacher-forced), and `gold_rank_pr` shrinking `19.3 → 12.2`. Meanwhile, [SJH3-c1-s0/summary.json](file:///workspace/latents/runs/SJH3-c1-s0/summary.json) already has `rec = 0.021` and `step_decode_exact = 40.5%` valid (`35.9%` test) yet only `12.2%` test accuracy (`14.3%` on `2`-step). Before telling the user StepJEPA on this H-Net fails and asking for a new direction per [CLAUDE.md](file:///workspace/latents/CLAUDE.md#L6), we need to know *where* the `84–91%` gap occurs (encoder/decoder bottleneck vs 1-step predictor arithmetic vs rollout compounding).
   - **Why not `(b)` ProntoQA bytes:** [train-00000-of-00001.parquet](file:///workspace/latents/data/prontoqa_cand/fengyang0317/data/train-00000-of-00001.parquet) has `621`-byte questions and `41–42`-byte English steps, `C-B1` was fine-tuned on arithmetic rather than ProntoQA, and [SJ3-pronto-s0.log](file:///workspace/latents/logs/stepjepa/SJ3-pronto-s0.log) needed `60` epochs (`82` min) with `p_drop=0.5` to grok a binary label — slow and confounded.
   - **Why not `(c)` blind `K=4` / per-chunk / more steps yet:** In [SJH3-c1-s0/final.pt](file:///workspace/latents/runs/SJH3-c1-s0/final.pt), `W_in`/`W_out` effective rank is `~141/256` while `gold_rank_pr` is only `12–22` (vs `69.7` in [SJ3-pronto-s0.log](file:///workspace/latents/logs/stepjepa/SJ3-pronto-s0.log)) and `2`-step already fails at `14–20%`. Worse, StepJEPA Table 14 itself gets only `31.0 ± 7.6%` on tokenized 19M pretrained `iGSM-Small` (vs `97.1%` CoT), needing `124M–1B` (`90.8–98.8%`) for arithmetic; here `T7` is `22.5M` (`7` layers, `D1=512`, `D0=256`, byte-level) and plain [C-B1-plain-cot/chunks.txt](file:///workspace/latents/runs/C-B1-plain-cot/chunks.txt) uses `~3–4` chunks per step (`m=97|-|45=52|.`) to compute mod-100 arithmetic. So a `~40–60` min `K=4` or per-chunk run risks repeating a known capacity limit unless the diagnostic isolates `E+D` vs `P`.

2. **Exact diagnostic to run (cost: `< 1 min` on 1× H100, `~$0.13`, zero training, no edits to `latents/` or `scripts/stepjepa_hnet.py`):**
   - Load `runs/SJH3-c1-s0/final.pt` (`ck["sj"]`, `ck["args"]`) on the `200` fixed `valid` problems (`tasks.problem(random.Random(12345), 2 + i % 5)` in [scripts/stepjepa_hnet.py](file:///workspace/latents/scripts/stepjepa_hnet.py#L272-L273)) with `HNetStepJEPA.encode`, `predict`, `decode_greedy`, and `readout_logits` ([latents/stepjepa_hnet.py](file:///workspace/latents/latents/stepjepa_hnet.py#L161-L283)), and log:
     1. **Reconstruction (`E+D` ceiling):** `D(z_gold)` exact-step match and `R(x, z_gold)` answer accuracy.
     2. **Teacher-forced (`P` 1-step) vs Rollout (`P` closed-loop):** `D(zhat_tf)` exact match and `R(x, zhat_tf)` accuracy vs `D(zhat_ro)` and `R(x, zhat_ro)`, split by step index (`s_1` variable copy `"a=17."` vs arithmetic steps `s_2..s_T` `"b=17+25=42."`) and by problem step count (`2` vs `6`).
     3. **Error anatomy on failed `D(zhat_tf)` / `D(zhat_ro)` arithmetic steps:** exact match on the **prefix** before the last `"="` (`"b=17+25="`) vs exact match on the **result digits** after `"="` (`"42."`), plus cosine/MSE between `zhat_tf` and `z_gold`.

   Concrete one-off command (runs directly without modifying repo files):
   ```bash
   python - <<'EOF'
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
   EOF
   ```

3. **Go / no-go decision from the 1-minute output:**
   - **If `D(z_gold)` & `R(x, z_gold)` are high (`>= 80%`) while `D(zhat_tf)` already fails on the result digits (`dig` low even when `pfx` is high, and `R(x, zhat_tf) < 40%`):** this proves `P` on `22.5M` `T7` (`K=2, M=2`) cannot compute the 1-step mod-100 transition in latent space. **Do not launch another 4k run**; report `(d)` to the user with these exact numbers and propose either pivoting away from StepJEPA on `C-B1` (per [CLAUDE.md](file:///workspace/latents/CLAUDE.md#L6)) or explicitly getting user sign-off to test `K=4` or a `124M+` backbone.
   - **If `D(z_gold)` itself is `< 70%`:** the `K=2 x 256` step bottleneck is in `E+D` (making `K=4` the one targeted test if the user wants to pursue StepJEPA).
   - **If `D(zhat_tf)` & `R(x, zhat_tf)` are high (`>= 70%`) and only `ro` collapses (`tf >> ro`):** the issue is purely rollout compounding (`s_ro`/`p_ro`), not predictor arithmetic capacity.

**Recommendation:** Run the 1-minute zero-training `TF` vs `RO` and prefix-vs-digit diagnostic on `runs/SJH3-c1-s0/final.pt` first, then report `(d)` to the user unless it points to an isolated rollout or `K=2` `E+D` bottleneck.
