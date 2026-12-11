### End-to-End Audit: StepJEPA on H-Net vs Normal H-Net (C-B1)

CPU checks ran cleanly in `/tmp/neon/cpu_checks.py` (`CUDA_VISIBLE_DEVICES=""`); `flash_attn` / `hnet` require CUDA at import time (`torch.cuda.current_device()` inside [layer_norm.py](file:///workspace/latents/.venv/lib/python3.12/site-packages/flash_attn/ops/triton/layer_norm.py#L37)), so the exact per-layer GPU equivalence check is provided below for Claude to run.

---

#### 1. `latents/stepjepa_hnet.py` vs Normal H-Net Forward

1. **`HNetStepJEPA.t7` attention blocks, norms, QKV, scale, RoPE, MLP, final norm** — **IDENTICAL** (for C-B1)
   - [t7](file:///workspace/latents/latents/stepjepa_hnet.py#L82-L110) loops over `self.iso.layers` (`T7`), using the exact same `blk.norm1` / `blk.norm2(..., prenorm=True, residual_in_fp32=True)` and `self.iso.rmsnorm(..., prenorm=False, residual_in_fp32=True)` as [Block.forward](file:///workspace/latents/third_party/hnet/hnet/modules/block.py#L108-L137) and [Isotropic.forward](file:///workspace/latents/third_party/hnet/hnet/modules/isotropic.py#L122-L187).
   - `Wqkv` split (`.view(B, Mp, 3, -1, mx.head_dim).unbind(2)`), `out_proj`, and `blk.mlp` (`SwiGLU`) match [CausalMHA.forward](file:///workspace/latents/third_party/hnet/hnet/modules/mha.py#L379-L404) and [Block.forward](file:///workspace/latents/third_party/hnet/hnet/modules/block.py#L128-L136).
   - `softmax_scale`: `F.scaled_dot_product_attention` uses `1 / sqrt(head_dim)`, matching C-B1 (`mx.softmax_scale=None`, `window_size[1]=-1`). *(Dormant caveat: `t7` does not forward `mx.softmax_scale` or `mx.window_size` if a future config sets them.)*
   - [rotary_at](file:///workspace/latents/latents/stepjepa_hnet.py#L32-L37): non-interleaved (`x[..., :rd//2]`, `x[..., rd//2:rd]`, `rest = x[..., rd:]`) using `mx.rotary_emb.inv_freq` and `rd = mx.rotary_emb_dim` (`32`). Verified on CPU against [apply_rotary_emb_torch](file:///workspace/latents/third_party/hnet/hnet/modules/rotary.py#L21-L40) at sequential positions: `max_abs = 0.0` in both `fp32` and `bf16`.
   - Padding in `t7` (`Mp = ceil_16(M)`): matches [Rollout.layout](file:///workspace/latents/latents/rollout.py#L73); padding rows `M:Mp` only attend to themselves (`mm[:, M:Mp, M:Mp] = True` on the diagonal) and real rows `:M` have `mm[:, :M, M:] == False`.

2. **`HNetStepJEPA.pad` dtype vs `forward_lm` / `HNet.forward`** — **ACCIDENTAL (minor) precision difference**
   - At [latents/stepjepa_hnet.py:79](file:///workspace/latents/latents/stepjepa_hnet.py#L79), `pad()` explicitly casts `pad_dimension` (`fp32`) to `v.dtype` (`bf16` from `bb.encoder`), so `hp` enters layer 0 of `t7` in `bfloat16` (and `pad_dimension` enters `residual_in_fp32=True` rounded to `bf16`).
   - In [forward_lm](file:///workspace/latents/latents/models.py#L390) and [HNet.forward](file:///workspace/latents/third_party/hnet/hnet/models/hnet.py#L228-L230), `torch.cat((hc, pad_dimension.expand(...)))` does **not** cast `pad_dimension`, so `bf16 + fp32` promotes the entire `hp` tensor to `float32` before layer 0 `blk.norm1` (so layer 0 `norm1` runs in `fp32`, `pad_dimension` stays `fp32` in the residual stream, and `Wqkv` autocasts `hcur` to `bf16`). *(Note: [Rollout.run_pass](file:///workspace/latents/latents/rollout.py#L116) and [Coconut.pad](file:///workspace/latents/latents/coconut.py#L87) do the same `.to(v.dtype)` cast as `HNetStepJEPA.pad`.)*
   - **Fix** (only if exact dtype identity with `forward_lm` is wanted): change `p.expand(*v.shape[:-1], -1).to(v.dtype)` to `p.expand(*v.shape[:-1], -1)` in [latents/stepjepa_hnet.py:79](file:///workspace/latents/latents/stepjepa_hnet.py#L79).

3. **Residual mismatch in the known `0.379 vs 0.379` / `0.564 vs 0.565` (98.5% / 100% argmax) check** — **bf16 / kernel path + item 2**
   - Aside from `pad()` casting `pad_dimension` to `bf16`, `t7` runs `SDPBackend.EFFICIENT_ATTENTION` on `Mp`-padded tensors with `rotary_at` multiplying in `bf16`, while `forward_lm` runs `flash_attn_varlen_qkvpacked_func` with Triton `apply_rotary` accumulating in `fp32` registers ([rotary.py:73-86](file:///workspace/latents/.venv/lib/python3.12/site-packages/flash_attn/ops/triton/rotary.py#L73-L86)). Because `FlashCausalSelfAttention` requires `fp16`/`bf16` ([mha.py:55](file:///workspace/latents/third_party/hnet/hnet/modules/mha.py#L55)), `HNet.forward` cannot run in `fp32`, so Claude can run the GPU check below to separate the `pad()` dtype difference from `FlashAttn` vs `EFFICIENT_ATTENTION`/`MATH` per layer:

   ```bash
   python - <<'EOF'
   import random, sys, torch, torch.nn.functional as F
   sys.path.insert(0, "."); sys.path.insert(0, "scripts")
   import latents
   from latents import tasks
   from latents.models import forward_lm
   from latents.stepjepa_hnet import HNetStepJEPA
   from latents.stepjepa_tf import causal_mask
   from show_cuts import load_any

   dev = "cuda"
   cfg, m, _ = load_any("runs/C-B1-plain-cot", dev)
   sj = HNetStepJEPA(m, K=2, M=2, J=32, N=cfg["model"]["N"]).to(dev).eval()
   rng = random.Random(42)
   docs = [bytes([254]) + tasks.document(tasks.problem(rng, 4)) for _ in range(2)]
   for idx_d, d in enumerate(docs):
       x = torch.tensor(list(d), dtype=torch.long, device=dev)[None]
       v = torch.ones_like(x, dtype=torch.bool)
       with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
           out_lm = forward_lm(m, x)
           c, hp, cv = sj.chunks(x, v, sj.role_b["step"])
           Mc = cv.shape[1]
           pos = torch.arange(Mc, device=dev)[None]
           mask = causal_mask(cv)

           # Per-layer hooks on m.backbone.main_network.main_network (FlashAttn) vs t7 (EFFICIENT_ATTENTION)
           iso = sj.iso
           flash_outs = []
           hks = [b.register_forward_hook(lambda mod, inp, out: flash_outs.append((out[0].detach(), out[1].detach())))
                  for b in iso.layers]
           pad_fp32 = torch.cat((out_lm.chunks, sj.inner.pad_dimension.expand(out_lm.chunks.shape[0], -1)), -1)
           _ = iso(pad_fp32, cu_seqlens=c["cu1"], max_seqlen=Mc)
           for hk in hks: hk.remove()

           def run_t7(h_in, backend):
               Mp = (Mc + 15) // 16 * 16
               h = F.pad(h_in, (0, 0, 0, Mp - Mc)) if Mp != Mc else h_in
               p = F.pad(pos, (0, Mp - Mc)) if Mp != Mc else pos
               mm = mask
               if Mp != Mc:
                   mm = torch.zeros(1, Mp, Mp, dtype=torch.bool, device=dev)
                   mm[:, :Mc, :Mc] = mask
                   mm[:, torch.arange(Mc, Mp), torch.arange(Mc, Mp)] = True
               res, hcur, louts = None, h, []
               for blk in iso.layers:
                   hcur, res = blk.norm1(hcur, residual=res, prenorm=True, residual_in_fp32=True)
                   mx = blk.mixer
                   q, k, v_ = mx.Wqkv(hcur).view(1, Mp, 3, -1, mx.head_dim).unbind(2)
                   if mx.rotary_emb_dim > 0:
                       from latents.stepjepa_hnet import rotary_at
                       q = rotary_at(q, p, mx.rotary_emb.inv_freq, mx.rotary_emb_dim)
                       k = rotary_at(k, p, mx.rotary_emb.inv_freq, mx.rotary_emb_dim)
                   with torch.nn.attention.sdpa_kernel(backend):
                       o = F.scaled_dot_product_attention(q.transpose(1,2), k.to(q.dtype).transpose(1,2),
                                                          v_.to(q.dtype).transpose(1,2), attn_mask=mm[:, None])
                   hcur = mx.out_proj(o.transpose(1,2).reshape(1, Mp, -1))
                   if blk.mlp is not None:
                       hcur, res = blk.norm2(hcur, residual=res, prenorm=True, residual_in_fp32=True)
                       hcur = blk.mlp(hcur)
                   louts.append((hcur[:, :Mc].detach(), res[:, :Mc].detach()))
               z = iso.rmsnorm(hcur, residual=res, prenorm=False, residual_in_fp32=True)[:, :Mc]
               return louts, z

           from torch.nn.attention import SDPBackend
           lo_bf16, z_bf16 = run_t7(sj.pad(hp), SDPBackend.EFFICIENT_ATTENTION)
           lo_fp32in, z_fp32in = run_t7(pad_fp32[None], SDPBackend.EFFICIENT_ATTENTION)
           lo_math, z_math = run_t7(pad_fp32[None], SDPBackend.MATH)
           print(f"\nDoc {idx_d} (L={len(d)}, Mc={Mc}):")
           for li in range(len(iso.layers)):
               fh = flash_outs[li][0].float()
               print(f"  L{li} max|diff| vs Flash: pad_bf16+Eff={(lo_bf16[li][0][0].float()-fh).abs().max():.4e} "
                     f"pad_fp32+Eff={(lo_fp32in[li][0][0].float()-fh).abs().max():.4e} "
                     f"pad_fp32+Math={(lo_math[li][0][0].float()-fh).abs().max():.4e}")
           print(f"  Final z_full max|diff|: pad_bf16+Eff={(z_bf16[0].float()-out_lm.z_full.float()).abs().max():.4e}, "
                 f"pad_fp32+Eff={(z_fp32in[0].float()-out_lm.z_full.float()).abs().max():.4e}, "
                 f"pad_fp32+Math={(z_math[0].float()-out_lm.z_full.float()).abs().max():.4e}")
           lg_sj = sj.m.lm_head(sj.bytes_out(c, z_bf16[..., :sj.D0]))
           lg_fp = sj.m.lm_head(sj.bytes_out(c, z_fp32in[..., :sj.D0]))
           for tag, lg in (("pad_bf16+Eff", lg_sj), ("pad_fp32+Eff", lg_fp)):
               ce0 = F.cross_entropy(out_lm.logits[:, :-1].float().flatten(0,1), x[:, 1:].flatten())
               ce1 = F.cross_entropy(lg[:, :-1].float().flatten(0,1), x[:, 1:].flatten())
               ag = (lg[:, :-1].argmax(-1) == out_lm.logits[:, :-1].argmax(-1)).float().mean()
               print(f"  {tag}: ce_lm={ce0:.5f} ce_sj={ce1:.5f} argmax_agree={ag*100:.2f}%")
   EOF
   ```

4. **`chunks()` (`latents/stepjepa_hnet.py:113-145`)** — **IDENTICAL**
   - `embeddings(x) + role` (`role_b` initialized to zeros), `bb.encoder(..., cu_seqlens=cu, max_seqlen=L)`, `bb.routing_module(h, cu_seqlens=cu)`, and `bb.chunk_layer(h, bp.boundary_mask, cu)` match [forward_lm](file:///workspace/latents/latents/models.py#L356-L381) identically.
   - `force_first=True` ([latents/stepjepa_hnet.py:122-130](file:///workspace/latents/latents/stepjepa_hnet.py#L122-L130)) sets `boundary_prob=[0.0, 1.0]`, `boundary_mask|=f`, `selected_probs=1.0` at bytes 0 and 1, matching [force_cuts](file:///workspace/latents/latents/models.py#L428-L436) when byte 0 is a hole.
   - `[..., :D0]` truncation of `t7` output in [encode](file:///workspace/latents/latents/stepjepa_hnet.py#L165), [_decode_logits](file:///workspace/latents/latents/stepjepa_hnet.py#L233), and [readout_logits](file:///workspace/latents/latents/stepjepa_hnet.py#L281) matches [forward_lm:398](file:///workspace/latents/latents/models.py#L398) and [HNet.forward:299](file:///workspace/latents/third_party/hnet/hnet/models/hnet.py#L299) (`predict` keeps full `D1` before `W_out`, matching `z_full`).

5. **`bytes_out()` (`latents/stepjepa_hnet.py:147-157`)** — **IDENTICAL**
   - `bb.residual_proj`, `bb.dechunk_layer`, `bb.residual_func`, optional `m.dec_emb`, and `bb.decoder(..., cu_seqlens=c["cu"], max_seqlen=c["L"])` match [forward_lm:367,414-420](file:///workspace/latents/latents/models.py#L414-L420) identically.

---

#### 2. `scripts/stepjepa_hnet.py` vs C-B1 Training & Evaluation

6. **Written-reasoning loss (`cot_loss`, `packed_loss`) & data stream vs C-B1** — **INTENDED difference** (documented in [scripts/stepjepa_hnet.py:12-13,22-23](file:///workspace/latents/scripts/stepjepa_hnet.py#L12-L23))
   - C-B1 (`latents/train.py`, [config.yaml](file:///workspace/latents/runs/C-B1-plain-cot/config.yaml#L4-L7)): trained on random `8192`-byte windows from `data/task_arith/train.u8` (mid-document packed stream), batch size `32` (`262,144` bytes/step, `762` steps = `200M` bytes).
   - `scripts/stepjepa_hnet.py`: half `32` single problems (`SEP + Q + CoT + answer`, 0-padded to `ceil_64(L)`, all problems in a batch sharing one sampled step count `n_st in [2, 6]`), half `2 x 2048`-byte windows from `data/task_arith/train.u8` (`~7.6k` real bytes/step in written loss, `4000` steps). Both `cot_loss` and `packed_loss` call `model_forward(m, x, mc)` identically to `latents/train.py`.

7. **Ratio loss** — **INTENDED difference** (documented in [scripts/stepjepa_hnet.py:17-18](file:///workspace/latents/scripts/stepjepa_hnet.py#L17-L18)), with one **minor boundary discrepancy**:
   - C-B1: whole-window `ratio_loss(out.bpred[0], N=5, keep=None)` with `alpha=0.03`.
   - `scripts/stepjepa_hnet.py`: split `0.5 * (ratio(q) + ratio(rest))` in `packed_loss` ([L104-L105](file:///workspace/latents/scripts/stepjepa_hnet.py#L104-L105)) and `cot_loss` ([L132-L133](file:///workspace/latents/scripts/stepjepa_hnet.py#L132-L133)), plus `alpha * mean(sj.ratio_terms)` on question bytes in StepJEPA passes ([L305-L308](file:///workspace/latents/scripts/stepjepa_hnet.py#L305-L308)).
   - **Minor accidental difference**: [cot_loss:126](file:///workspace/latents/scripts/stepjepa_hnet.py#L126) sets `q[i, :1 + len(e["q"].encode())] = True`, which puts byte `0` (`SEP = 254`) inside `q`, whereas `packed_loss` uses [question_mask](file:///workspace/latents/latents/health.py#L106-L117), which starts `q` at `"Q: "` and puts `SEP = 254` in `~q` (verified on CPU: `(0, 43)` vs `[1, 43]`). **Fix** (to match `question_mask`): use `q[i, 1 : 1 + len(e["q"].encode())] = True` at [scripts/stepjepa_hnet.py:126](file:///workspace/latents/scripts/stepjepa_hnet.py#L126) (though note `coconut.py:236` also includes `BOS` in `qlen`).

8. **Optimizer groups, LR multipliers, weight decay, schedule, clip** — **INTENDED differences** (documented in [scripts/stepjepa_hnet.py:14,16-17,232](file:///workspace/latents/scripts/stepjepa_hnet.py#L14-L17)), with **dormant/minor differences**:
   - **LR multipliers**: main network keeps `mults[1] = 0.959166`; byte level uses `--byte_mult 1.0` instead of C-B1's `mults[0] = 3.033150` (intended). On C-B1's 124 checkpoint tensors, `byte_mods` matches every non-`backbone.main_network.*` parameter (`0` mismatches verified on CPU).
   - **Weight decay (`0.1`)**: on C-B1's 124 tensors, `p.ndim >= 2 and "embeddings" not in n` produces the **exact same** decay / no-decay split as [latents/models.py:507](file:///workspace/latents/latents/models.py#L507) (`0` mismatches verified on CPU, including `conv1d.weight` 3D in decay and `embeddings.weight` / 1D params in no-decay). *(Dormant accidental gap: [scripts/stepjepa_hnet.py:265-266](file:///workspace/latents/scripts/stepjepa_hnet.py#L265-L266) omits `"dec_emb"` and `"level_emb"` from no-decay, unlike `models.py:507`; harmless for C-B1 which has neither. Fix: add `"dec_emb" not in n and "level_emb" not in n`.)*
   - **Schedule & clip**: cosine to `0.15x` over `4000` steps with `5%` warmup (`200` steps) vs C-B1's `762`-step WSD (`5%` warmup, constant, `20%` `1-sqrt` cooldown to `0`) — **INTENDED**. Clip `1.0` matches C-B1 (plus `if torch.isfinite(gn)` guard at [L319](file:///workspace/latents/scripts/stepjepa_hnet.py#L319)). `train.py` sets `AdamW(..., fused=True)` and `allow_tf32=True`; `scripts/stepjepa_hnet.py` leaves defaults (negligible under `bf16` autocast).

9. **Health panel (`scripts/stepjepa_hnet.py:138-175`)** — **IDENTICAL core checks, INTENDED window-size & single-problem additions**
   - Calls the exact same `model_forward`, [batch_health](file:///workspace/latents/latents/health.py#L54-L103), and [question_cut_stats](file:///workspace/latents/latents/health.py#L121-L130) as `latents/train.py`, on `16 x 2048`-byte windows (`default_rng(0)`) instead of `train.py`'s `256 x 8192` contiguous eval windows, plus the `64` single-problem `single_bpb` / `single_swap_nats` check (documented in [scripts/stepjepa_hnet.py:22-23,26](file:///workspace/latents/scripts/stepjepa_hnet.py#L22-L26)).

10. **Evaluation (`eval_cot` via `Coconut.answer(..., stage=0)` and `score`)** — **IDENTICAL** to `scripts/coconut_eval.py --modes written`
    - [eval_cot](file:///workspace/latents/scripts/stepjepa_hnet.py#L197-L203) constructs `Coconut(m, mc)` with the exact same defaults (`c=1, feed="full", read="stop", fresh=0, ground=0.0`) as [scripts/coconut_eval.py:41-42](file:///workspace/latents/scripts/coconut_eval.py#L41-L42) for C-B1, runs `co.answer(..., stage=0, max_new=400)` under `model.eval()` and `torch.autocast("cuda", dtype=torch.bfloat16)`, and scores with `latents.coconut.score`. (Batch size `200` vs `128` only changes right-padding multiple-of-64 length, which does not affect causal predictions.)

---

#### 3. Silent / Accidental Differences Check

11. **`sj.eval()` / `sj.train()` never called (`scripts/stepjepa_hnet.py:281,285,333`)** — **ACCIDENTAL difference**
    - `evaluate()` ([L281, L285](file:///workspace/latents/scripts/stepjepa_hnet.py#L281-L285)) and final test eval ([L333](file:///workspace/latents/scripts/stepjepa_hnet.py#L333)) call `m.eval()` / `m.train()`, leaving `sj.training == True` during `eval_sj` (because `m` is a child of `sj`, not vice versa).
    - As a result, [latents/stepjepa_hnet.py:131-133](file:///workspace/latents/latents/stepjepa_hnet.py#L131-L133) (`if track and self.N is not None and self.training: self.ratio_terms.append(...)`) keeps appending `no_grad` `ratio_loss` tensors to `sj.ratio_terms` across all validation and test `predict`/`readout_logits` calls (cleared only at the start of the next training step at [L303](file:///workspace/latents/scripts/stepjepa_hnet.py#L303)). `m` itself has no dropout/batchnorm, so forward numerics of `m` are unaffected, but `sj.ratio_terms` leaks/accumulates during eval.
    - **Fix**: use `(sj or m).eval()` and `(sj or m).train()` at [scripts/stepjepa_hnet.py:251,281,285,333](file:///workspace/latents/scripts/stepjepa_hnet.py#L281-L285).

12. **Autocast dtype** — **IDENTICAL** (`torch.autocast(device_type="cuda", dtype=torch.bfloat16)` in both `latents/train.py:246`, `scripts/coconut_eval.py:44`, and `scripts/stepjepa_hnet.py:277,282,301,340`), modulo the `pad_dimension` cast in item 2.

13. **BOS / SEP byte `254` handling** — **IDENTICAL** across `tasks.py`, `coconut.py`, `latents/stepjepa_hnet.py` (`BOS = 254`), and `scripts/stepjepa_hnet.py` (`SEP = 254`, `ByteTok.bos = 254`), modulo the 1-byte `q` mask inclusion in item 7.

14. **Padding byte `0` seen by encoder / router and positions of padding chunks** — **IDENTICAL / SAFE**
    - Right-padding with `0` in `ByteTok.pad`, `cot_loss`, and `Coconut.batch` passes `0` bytes through `encoder` (`m4`), `routing_module`, `dechunk_layer`, and `decoder` (`m4`), which can create trailing padding chunks in `chunks()`.
    - Because `encoder`, `dechunk_layer`, `decoder`, and `t7` are strictly causal, trailing `0`s never affect earlier real bytes/chunks. `chunks()` sets `cv = valid[row, idx[:, 1]]` (`False` on padding chunks), `encode` pools only over `valid`, `predict` and `readout_logits` set `xlen = qv.sum(1)` (real question chunks only, verified on CPU) and mask `~qv` out of `causal_mask(valid)`, `ratio_loss` uses `keep=valid.flatten()`, and `cot_loss` masks targets with `on = v[:, 1:]`.

---

**Verdict:** `latents/stepjepa_hnet.py` and `scripts/stepjepa_hnet.py` faithfully reproduce the normal H-Net forward, written-reasoning loss, and C-B1 evaluation, with only one clean accidental bug (`m.eval()` instead of `(sj or m).eval()` leaving `sj.training=True` during eval) plus a minor `pad_dimension` `bf16`-vs-`fp32` cast difference in `HNetStepJEPA.pad` (alongside expected `EFFICIENT_ATTENTION` vs `FlashAttn` kernel noise, verifiable by the GPU check above).
