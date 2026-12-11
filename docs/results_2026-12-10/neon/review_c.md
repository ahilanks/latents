Running CPU verification checks on `StepJEPA` (`predict` vs sequential rollout equivalence, `compact`/`shared` RoPE positions, `step_emb`, `decode_loss`/`decode_greedy` alignment, `readout_logits`, and dropout behavior) and waiting for completion.
Running the end-to-end CPU check on ProntoQA data (`sj_loss`, `sj_eval`, `cot_loss`, `cot_eval`, and gradient flow) and waiting for it to finish.
No project files were modified and no running processes were touched. All CPU checks were run under `/tmp/neon/` using `.venv/bin/python` and compared against the HTML/text of [arXiv 2611.40377v3](https://arxiv.org/html/2611.40377v3).

**Summary:** No severe or correctness-breaking bugs were found in the updated implementation or in the active `SJ2-pronto-s0` / `COT2-pronto-s0` defaults. All three findings from [review_a.md](file:///workspace/latents/logs/neon/review_a.md) are fixed, `step_emb` ("abs. emb.") and `compact` RoPE match the paper's architecture, and only three minor discrepancies/edge cases remain (none of which affect the current ProntoQA runs).

---

### 1. Verification of the three prior findings

1. **Table 16 19M Scratch ProntoQA recipe — Fixed**
   - [scripts/stepjepa_repro.py:264-288](file:///workspace/latents/scripts/stepjepa_repro.py#L264-L288), [scripts/stepjepa_repro.py:134-135](file:///workspace/latents/scripts/stepjepa_repro.py#L134-L135), [scripts/stepjepa_repro.py:304](file:///workspace/latents/scripts/stepjepa_repro.py#L304), [latents/stepjepa_tf.py:64-72](file:///workspace/latents/latents/stepjepa_tf.py#L64-L72), [latents/stepjepa_tf.py:153](file:///workspace/latents/latents/stepjepa_tf.py#L153): Defaults now match Table 16 Row 6 and Appendix E (`lr=5e-4`, `beta2=0.999`, `clip=2.0`, `wd=0.05` on all parameters for `stepjepa`, `dropout=0.1` disabled via `drop=False` in `encode`, `K=2`, `M=1`, `s_ro=2`, `p_ro=0.0`, `w_cot=0`, `alpha_g=0`, `p_drop=0.5`, `J=0`, `step_emb=1`, `positions="compact"`, `sig_pred=0` i.e. SIGReg on gold `z` only, `Ls=32`, `La=8`, 60 epochs, cosine decay to `0.15x`, `lambda_ramp=3000`, effective batch `128` via `4 x 32` micro-batches).
   - *(Documented deviation/assumption)*: As noted in [scripts/stepjepa_repro.py:11,14](file:///workspace/latents/scripts/stepjepa_repro.py#L11-L14) and Appendix E of the paper, `4 x 32` gradient accumulation computes `sigreg(z)` per micro-batch (`N=448` vectors rather than `1792`), and `warmup=100`, `beta1=0.9`, `t_max=12` are assumed where the paper does not give exact values for ProntoQA.

2. **Post-EOS answer parsing in `sj_eval` — Fixed**
   - [scripts/stepjepa_repro.py:176-184](file:///workspace/latents/scripts/stepjepa_repro.py#L176-L184): `sj_eval` now loops up to `a.La` (`8`), stops once `(out == tk.eos).any(1).all()`, truncates each row at its first `tk.eos` (`o[: o.index(tk.eos)] if tk.eos in o else o`), and scores `tk.t.decode(o).strip() == ch[r]["a"]`. Step-by-step logit equivalence between `sj_eval`'s `torch.cat((out, zeros), 1)` dummy-tail call and training `readout_logits` was verified on CPU (`< 1e-5` max diff across all positions).

3. **Step canvas `<eos>` padding, `decode_greedy` stopping, and exact-match scoring — Fixed**
   - [scripts/stepjepa_repro.py:78-91](file:///workspace/latents/scripts/stepjepa_repro.py#L78-L91), [scripts/stepjepa_repro.py:188-194](file:///workspace/latents/scripts/stepjepa_repro.py#L188-L194), [latents/stepjepa_tf.py:208-235](file:///workspace/latents/latents/stepjepa_tf.py#L208-L235): `canvas(ids, width, tk.eos)` appends `<eos>` and pads with `<eos>` to `Ls=32` / `La=8` (verified on CPU across all 9,000/200/800 ProntoQA examples: max step length is `18` tokens, max answer length is `1` token, `0` round-trip mismatches on the first 200 examples per split), `decode_loss` averages cross-entropy over all `Ls` canvas positions (matching Appendix A), `decode_greedy` stops on `eos` and matches `decode_loss` logits step-by-step (`< 1e-5`), and `sj_eval` truncates at the first `tk.eos` and checks exact string equality.

---

### 2. Match to Table 16 ("abs. emb." and "compact RoPE") and Appendix A

- **"abs. emb." (`step_emb`) — Matches:**
  In Section 2.3 and Appendix A.1, the paper defines "abs. emb." as **learned absolute step-index embeddings** (omitted in horizon-free runs, retained with `J=0` in earlier in-distribution runs such as Table 16's ProntoQA row). In [latents/stepjepa_tf.py:129-131](file:///workspace/latents/latents/stepjepa_tf.py#L129-L131), [latents/stepjepa_tf.py:168-170](file:///workspace/latents/latents/stepjepa_tf.py#L168-L170), [latents/stepjepa_tf.py:193-194](file:///workspace/latents/latents/stepjepa_tf.py#L193-L194), [latents/stepjepa_tf.py:203](file:///workspace/latents/latents/stepjepa_tf.py#L203), and [latents/stepjepa_tf.py:246-247](file:///workspace/latents/latents/stepjepa_tf.py#L246-L247), `step_emb(t)` is added to committed slots `L_t` (`t=0..T-1`), draft slots `D_t` (`t=1..T`), and readout slots `zhat_t` (`t=1..T`). Every representation of step `t` (draft, committed, and readout) receives the identical `step_emb(t)`. Verified on CPU that `sj_loss.backward()` on ProntoQA (`T=6`) produces nonzero gradients on `step_emb.weight[0..6]` and zero elsewhere.

- **"compact RoPE" (`positions="compact"`) — Matches:**
  In Section 2.3, Appendix A.1, Appendix A.2 item 3, and Appendix F, "compact RoPE" is contrasted with "shared latent RoPE" (`|x| + delta + k` for every step in `P` and `|x| + k` in `R`):
  - In `predict` ([latents/stepjepa_tf.py:187-191](file:///workspace/latents/latents/stepjepa_tf.py#L187-L191)), committed `L_j` gets `|x| + delta + j*K + k` and draft `D_t` gets `|x| + delta + t*K + k` (verified for `T=3, K=2`: `[0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7]`), so drafts and committed latents of step `t` share the same consecutive `K`-wide positions without wasting `2*K` positions per block.
  - In `readout_logits` ([latents/stepjepa_tf.py:258-262](file:///workspace/latents/latents/stepjepa_tf.py#L258-L262)), `zhat_t` (`t=1..T`) gets `|x| + t*K + k` (`[2, 3, 4, 5, 6, 7]` for `T=3, K=2`), matching the exact positions `D_t` had in `predict`, followed by answer positions `|x| + (T+1)*K + arange(La)`. *(Note: `zhat_1` starts at `|x| + K` rather than `|x| + 0` because `z_0` is not passed to `R`; the paper does not disambiguate `|x| + t*K` vs `|x| + (t-1)*K` in compact readout, and both preserve identical relative `zhat`–`zhat` and `zhat`–`ans` distances.)*

---

### 3. New / remaining findings (ordered most notable first; none break training or eval)

1. **Missing 6th role embedding `e_canv` (`D` reuses `role["step"]`), plus `role["draft"]` added on pass 1**
   - **Location:** [latents/stepjepa_tf.py:135-136](file:///workspace/latents/latents/stepjepa_tf.py#L135-L136), [latents/stepjepa_tf.py:194](file:///workspace/latents/latents/stepjepa_tf.py#L194), [latents/stepjepa_tf.py:214](file:///workspace/latents/latents/stepjepa_tf.py#L214), [latents/stepjepa_tf.py:228](file:///workspace/latents/latents/stepjepa_tf.py#L228)
   - **What differs:**
     1. Paper Section 2.1 specifies **six** role embeddings (`e_prob, e_step, e_lat, e_draft, e_canv, e_ans`), using `e_canv` on step-decoding tokens in `D`. The code defines five (`"step", "lat", "draft", "prob", "ans"`) and reuses `self.role["step"]` on `canvas[:, :-1]` in `decode_loss` (`line 214`) and `out` in `decode_greedy` (`line 228`).
     2. Paper Algorithm 1 (line 2) and Appendix A.1 initialize pass-1 drafts as `draft^(0) <- u^(0)` with **no** `e_draft` on pass 1 (`u^(0)` absorbs the pass-1 offset). Line `194` uses `self.draft0 + self.role["draft"]`, and with `M=1` (`line 203` unused), `role["draft"]` is only ever summed with `draft0` (verified on CPU: `role["draft"].grad == draft0.grad.sum(0)`).
   - **Concrete scenario:** In `D`, `W_in(z) + e_lat` precedes the step tokens (unlike `E`, which starts with `BOS + e_step` and no `e_lat` prefix), so `D` and `E` remain distinguishable; `draft0 + role["draft"]` adds minor overparameterization (`sqrt(2) * 0.02` init std and `2x` slot-0 AdamW step before curvature adapts) without changing expressivity. Impact is negligible for ProntoQA.
   - **Sureness:** Confirmed by reading Section 2.1, Algorithm 1, [latents/stepjepa_tf.py](file:///workspace/latents/latents/stepjepa_tf.py), and CPU gradient checks.

2. **`StepJEPA(..., max_steps=16)` is not coupled to `a.t_max`, and `decode_greedy` relies on caller `eval()`**
   - **Location:** [latents/stepjepa_tf.py:122,129,231](file:///workspace/latents/latents/stepjepa_tf.py#L122-L129), [scripts/stepjepa_repro.py:280,299](file:///workspace/latents/scripts/stepjepa_repro.py#L280-L299)
   - **What is wrong:** `stepjepa_repro.py` does not pass `max_steps=a.t_max` when constructing `StepJEPA`, and `decode_greedy` calls `self.f.states(..., causal_mask(v))` without `drop=False`.
   - **Concrete scenario:** Both are completely safe under default ProntoQA settings (`a.t_max=12 <= 16`, and `sj_eval` is always called after `model.eval()` at lines `346` and `358`), but passing `--t_max 17` with `--step_emb 1` would trigger an `IndexError` in `predict` (`line 193`) if the model did not halt by step 16.
   - **Sureness:** Confirmed by reading the code.

3. **Unweighted micro-batch averaging on the final partial batch of each epoch**
   - **Location:** [scripts/stepjepa_repro.py:328-333](file:///workspace/latents/scripts/stepjepa_repro.py#L328-L333)
   - **What is wrong:** `(loss / n_micro).backward()` weights all micro-batches equally (`1/2`) even when `len(exs)` is not divisible by `a.micro` (`9000 % 128 = 40`, split `32 + 8` on the 71st step of each epoch), giving the 8-example tail `4x` per-example gradient weight on 1 of 71 optimizer updates per epoch.
   - **Concrete scenario:** Affects ~1.4% of updates; negligible optimization effect.
   - **Sureness:** Confirmed by reading the code.

---

### Checks verified with no bugs found

- **Masks, rollout equivalence, positions, and dropout:** Verified on CPU (for `positions in ("compact", "shared")`, `step_emb in (True, False)`, `M in (1, 2)` with variable-length padded prompts) that:
  - Sequential rollout (`sj_eval` style) matches parallel `predict` to `< 1e-5` max diff (no draft-to-draft or draft-to-committed leakage).
  - `encode` is deterministic in `train()` mode (`drop=False`, `0.0` diff), while `predict` applies dropout in `train()` mode and is deterministic in `eval()` mode (`0.0` diff).
  - `readout_logits(..., p_drop=0.5)` produces finite outputs with padded `x` and `m[:, Lx:, :Lx] &= keep[:, None, :]`.
- **End-to-end ProntoQA `sj_loss`, `sj_eval(detail=True)`, `cot_loss`, `cot_eval`:** Ran cleanly on CPU against real ProntoQA validation examples with the default flags.
- **Parameter count & weight decay:** `TinyLlama` has `18,880,896` non-embedding parameters (`43,456,896` total), and `StepJEPA` adds `305,281` parameters (`0.698%` of total, `1.617%` of non-embedding), matching Table 15 (`0.30–0.32M`). `stepjepa` applies `wd=0.05` to all parameters while `cot` applies `wd=0.05` only to `p.dim() >= 2`.
