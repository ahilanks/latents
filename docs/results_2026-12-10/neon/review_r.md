1. **Loading `hnet_1stage_L` in our code**
   - **`build_model` ([latents/models.py](file:///workspace/latents/latents/models.py#L35-L51)):** Flatten `attn_cfg` from [hnet_1stage_L.json](file:///workspace/latents/third_party/hnet/configs/hnet_1stage_L.json) to top-level `num_heads`, `rotary_emb_dim`, `window_size`, add `vocab_size_padded: 256`, `tokenizer: "bytes"`, `pool_k: 0`, `alpha: 0.03`, and `N: 6` (check `round(1 / web_cut_rate)` at step 0 on GPU so `ratio_loss` matches the pretrained router's rate).
   - **State-dict mapping:** **None.** Verified on CPU/`meta`: all `214/214` keys and shapes in `runs/official/hnet_1stage_L/hnet_1stage_L.pt` (`679,405,312` params, `float32`) match `HNetForCausalLM` (`strict=True`), with `iso.arch_full = ['T']*22`, so [latents/stepjepa_hnet.py](file:///workspace/latents/latents/stepjepa_hnet.py#L40-L54) works unchanged.
   - **`load_any` / `latents.models`:** `latents/models.py` needs nothing; `load_any` ([scripts/show_cuts.py](file:///workspace/latents/scripts/show_cuts.py#L68-L80)) needs a ~6-line fallback when `final.pt` is absent to load a raw `*.pt` state dict + matching `third_party/hnet/configs/<name>.json` (and `latents/train.py` `load_init` if used there).
   - **Tokenizer & BOS:** `bytes` with **`BOS = 254` (`0xFE`)**, which matches official `ByteTokenizer.bos_idx = 254` ([tokenizers.py](file:///workspace/latents/third_party/hnet/hnet/utils/tokenizers.py#L4-L9)) and our `BOS = SEP = 254` ([stepjepa_hnet.py](file:///workspace/latents/scripts/stepjepa_hnet.py#L55)). Keep `EOS = 10` (`\n`) for the task's canvases (`tasks.py` lines end in `\n`; byte `10` and `254` are both well-trained in `hnet_1stage_L.pt`).

2. **Pre-fine-tune on written arithmetic first vs. directly from the official checkpoint**
   - **Run both `--mode cot` and `--mode stepjepa` (with `w_cot`) directly from `runs/official/hnet_1stage_L`.**
   - Why: avoids a 3rd pre-training run (~15–25 min), matches the StepJEPA paper's pretrained-backbone setup, prevents baking in `C-B1`-style sequential byte habits before StepJEPA trains, and gives an unconfounded 2-run comparison on the exact same starting weights (`w_cot` teaches the `task_arith` format while `lambda_J` ramps).

3. **Exact recipe (`scripts/stepjepa_hnet.py` flags) & 1× 80 GB GPU estimates**
   - **Important OOM fix first:** [scripts/stepjepa_hnet.py](file:///workspace/latents/scripts/stepjepa_hnet.py#L301-L318) runs the whole `batch` in one backward pass. At 680M (`T22`, `D1=1536`, no grad checkpointing), `batch=64` would use ~90–115 GB (inferred from ~10.9 GB weights/grads/AdamW + ~48k `T22` tokens live across `E`/`P`/`D`/`R` at ~1.2 MB/token) and **OOM on 80 GB**. Add `--micro_batch 16` (`4` accumulation steps) for ~38–45 GB peak VRAM, or without editing accumulation, use `--batch 16` (or `24`).
   - **Flags (StepJEPA):**
     `--mode stepjepa --init runs/official/hnet_1stage_L --K 2 --positions shared --step_emb 0 --J 32 --alpha_g 0.0 --w_byte_sj 0.5 --w_done 0.1 --w_cot 3.0 --packed 2 --packed_len 2048 --lr 1.5e-4 --byte_mult 1.0 --batch 64 --micro_batch 16 --steps 2500 --lambda_ramp 1500 --eval_every 500 --M 2 --s_ro 3 --p_ro 0.35 --w_sig 1.0 --sig_pred 1 --t_max 12 --Ls 16 --La 4`
   - **Flags (matched baseline):** same `--init`, `--lr 1.5e-4`, `--byte_mult 1.0`, `--packed 2 --packed_len 2048`, `--batch 64` (or `16`/`micro_batch 16`), `--steps 2500`, `--eval_every 500`, with `--mode cot`.
   - **Why these choices:**
     - `K=2` (`2 × 1024 = 2048` latent dims/step, already `4×` `C-B1`'s `512` dims and paper's Table 16 pretrained default; keep `K=4` only as escalation if `D(tf)` lags).
     - `positions=shared, step_emb=0, J=32`: avoids untrained `step_emb(7..12)` on OOD `2–8` / `2–12` steps (paper's depth-extrapolation setting; fallback `compact, step_emb=0, J=32` if `R(tf)` still trails `D(tf)`).
     - `alpha_g=0.0, w_byte_sj=0.5`: prevents `R` from coasting on `z_gold` (`SJH3` bug) and closed `R(tf)` in `SJH5` without hurting `reason_bpb`.
     - `w_done=0.1` + unit-scaled halt norm (already in `latents/stepjepa_hnet.py`): eliminated `SJH4`'s grad spikes (`gn <= 4.5` in `SJH5`).
     - `packed=2`: kept `reason_bpb` at `0.600` vs `1.22` in `SJH3`.
     - `lr=1.5e-4`: `~3×` width scaling from 26.5M's `5e-4` for a `1536`-wide pretrained 680M backbone.
   - **Estimated time (inferred, 1× H100 80 GB):** ~1.5–2.5 s/step -> **~15–20 min** for `--mode cot` (`2500` steps) and **~75–110 min** for `--mode stepjepa` (`2500` steps + evals; ~20–35 min if killed at step 500/1000).

4. **Stop gates (matched to `--mode cot` at the same step; `evaluate(0)` sets step-0 anchor)**
   - **Step 500 (health & stability):** `grad_norm < 5.0` after step 200 (hard stop if spikes `> 15` persist); `reason_bpb <= cot_reason_bpb + 0.15`; `reason_cut_rate_question` in `[0.10, 0.25]` (stop `< 0.08`); `reason_main_rank >= 8.0`; `single_swap_nats >= 0.30`; `pred_rank_pr >= 5.0` (stop `<= 3.0`); `rec <= 0.25`.
   - **Step 1000 (learning):** `valid.acc >= 0.15` and `step_decode_exact >= 0.15` (hard stop if `valid.acc < 0.05` & `ans_ro >= 1.05`, or `step_decode_exact < 0.05`); `ans_ro <= 0.85`; `jepa_tf <= 0.45`; `abs(mean_extra_steps) <= 0.5`.
   - **Step 1500 / 2000 (closed-loop rollout, full `lambda_J = 1` at 1500):** step 1500 `valid.acc >= 0.35` & `step_decode_exact >= 0.40` (stop `valid.acc < 0.20`); step 2000 `valid.acc >= 0.60` (stop `< 0.35`), `jepa_ro <= 0.20`, `abs(mean_extra_steps) <= 0.20`.
   - **Step 2500 (final):** run `test` (`2–8` steps), `long` (`2–12` steps), and zeroed/shuffled-latent eval (must drop to ~chance ~3% to rule out `R`/`m4` shortcuts).

5. **H-Net health baselines**
   - **Step 0 (`hnet_1stage_L` itself via `evaluate(0)`):** plays the role of `side-f3-plain-s1` (`web_*`, `reason_*`, `single_*` at update 0).
   - **Steps 500–2500 (matched `--mode cot` run from `hnet_1stage_L`):** plays the role of `COTH3-c1-s0` / `Cc-p06*`; run `--mode cot` first (~15–20 min) so its per-step health curve and accuracy ceiling are on disk before StepJEPA reaches step 500.

**Recommendation:** Add the raw-checkpoint fallback to `load_any` plus `--micro_batch 16` accumulation to `scripts/stepjepa_hnet.py`, run the 2500-step `--mode cot` baseline from `runs/official/hnet_1stage_L` (~15–20 min) to lock in the 680M health and accuracy bar, then launch `--mode stepjepa` directly from `runs/official/hnet_1stage_L` under the 500/1000/1500/2000 stop gates.
