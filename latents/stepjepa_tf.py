"""StepJEPA (Elshabrawy, Utiyama, Aji; arXiv 2611.40377 v3) on a small LLaMA-style Transformer, for reproducing the
paper's 19M from-scratch ProntoQA result (98.6% vs explicit CoT 49.3%) before porting the recipe to the H-Net.
The authors released no code; this follows the paper's Section 2 and Appendix A as read on 2026-12-10. Where the paper
gives no value, the choice is marked ASSUMED.

One shared backbone f plays four roles, separated by role embeddings and attention masks:
  E  encoder    each step s_t (t = 0..T) alone: [BOS + step tokens] + e_step -> final-layer states (after the final
                norm) -> K learned attention-pooling queries -> parameter-free LayerNorm -> z_t (K, d)
  P  predictor  [x + e_prob] [L_0] [D_1] [L_1] [D_2] ... [D_T] in one block-causal pass. L_t = K committed slots
                W_in z_t + e_lat; D_t = K private draft slots (pass 1: learned draft vectors + e_draft; pass m > 1:
                W_in zhat^(m-1)_t + e_draft). D_t attends to x, L_0..L_{t-1} and causally to its own block; nothing
                attends to another step's drafts. zhat_t = LN(W_out h_t) at D_t; M passes. Every latent slot has
                position |x| + delta + k (delta ~ U{0..J}); no step-index position.
                halting p_done_t = sigmoid(w_h . mean_k h_t^(M) + b_h).
  D  decoder    [W_in z_t + e_lat (positions 0..K-1)] [step canvas + e_canv (positions K..)]: next-token loss on the
                step canvas (step tokens, <eos>, <eos> padding to a fixed width; every position counts).
  R  readout    [x + e_prob] [W_in zhat_{1..T} + e_lat (positions |x| + 0..K-1)] [answer tokens + e_ans]: loss on the
                answer; each prompt key is dropped for the readout's queries with probability p_drop.
Losses (Eq. 1, unit weights): lambda_J * L_JEPA + SIGReg + (L_rec + L_pdec) + L_done + L_ans (w_cot = 0 on ProntoQA).
  L_JEPA = mean ||zhat - sg(z)||^2 (STOP-GRADIENT ON THE TARGET, as in the paper: NOT end to end); lambda_J ramps
  0 -> 1 over the first 3000 updates. SIGReg (LeJEPA): Epps-Pulley distance of 256 random 1-D projections to N(0,1),
  17-point grid on [-4, 4], weight exp(-xi^2/2); average of gold z, teacher-forced zhat, final-rollout zhat.
  Passes: teacher-forced (gold context latents); S_ro - 1 rollouts (context = the previous pass's predictions, z_0 gold,
  gradients through); a scheduled-sampling pass (each context latent is the detached teacher-forced prediction with
  probability p_ro, ramped 0 -> p_ro over the first half of training). JEPA / pdec / done / ans on the teacher-forced,
  final-rollout and scheduled-sampling passes; rec on gold z.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)


def rope(x, pos, base=10000.0):
    """x (B, H, L, dh), pos (B, L) long."""
    dh = x.shape[-1]
    inv = 1.0 / (base ** (torch.arange(0, dh, 2, device=x.device).float() / dh))
    ang = pos[:, None, :, None].float() * inv  # (B, 1, L, dh/2)
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, h, ff, dropout=0.0):
        super().__init__()
        self.h, self.p = h, dropout
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.w1, self.w3 = nn.Linear(d, ff, bias=False), nn.Linear(d, ff, bias=False)
        self.w2 = nn.Linear(ff, d, bias=False)

    def forward(self, x, pos, mask, drop=True):
        B, L, D = x.shape
        p = self.p if (drop and self.training) else 0.0
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q, pos), rope(k, pos)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None], dropout_p=p)
        x = x + F.dropout(self.o(a.transpose(1, 2).reshape(B, L, D)), p)
        y = self.n2(x)
        return x + F.dropout(self.w2(F.silu(self.w1(y)) * self.w3(y)), p)


class TinyLlama(nn.Module):
    """SMDM-AR / Diff_LLaMA_19M shape by default: 8 layers, width 384, 6 heads, SwiGLU 1536, vocab 32000 (19M
    non-embedding parameters, untied head)."""

    def __init__(self, vocab=32000, d=384, layers=8, heads=6, ff=1536, dropout=0.0):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(Block(d, heads, ff, dropout) for _ in range(layers))
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.d = d
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def states(self, h, pos, mask, drop=True):
        """h (B, L, d) input embeddings, pos (B, L), mask (B, L, L) bool (True = may attend). Final states after norm.
        drop=False: no dropout (StepJEPA's step encoder)."""
        for b in self.blocks:
            h = b(h, pos, mask, drop)
        return self.norm(h)


def causal_mask(valid):
    """valid (B, L) bool -> (B, L, L): causal over valid keys; padding queries see themselves (no empty rows)."""
    B, L = valid.shape
    m = torch.tril(torch.ones(L, L, dtype=torch.bool, device=valid.device))[None] & valid[:, None, :]
    return m | torch.eye(L, dtype=torch.bool, device=valid.device)[None]


def sigreg(v, n_dir=256, grid=17, lim=4.0):
    """LeJEPA's SIGReg: Epps-Pulley distance between each of n_dir random 1-D projections of v (N, d) and N(0, 1)."""
    v = v.float().reshape(-1, v.shape[-1])
    u = F.normalize(torch.randn(v.shape[-1], n_dir, device=v.device), dim=0)
    a = v @ u  # (N, n_dir)
    xi = torch.linspace(-lim, lim, grid, device=v.device)
    xa = a[:, :, None] * xi  # (N, n_dir, grid)
    re, im = torch.cos(xa).mean(0), torch.sin(xa).mean(0)
    tgt = torch.exp(-0.5 * xi ** 2)
    integrand = ((re - tgt) ** 2 + im ** 2) * tgt
    return torch.trapezoid(integrand, xi, dim=-1).mean()


class StepJEPA(nn.Module):
    def __init__(self, backbone, K=2, M=2, J=16, positions="shared", step_emb=False, max_steps=16):
        """positions: "shared" = every latent step at |x| + delta + slot (the refined recipe); "compact" = step t at
        |x| + t*K + slot (consecutive). step_emb: learned step-index embeddings added to the latent slots of step t
        ("abs. emb." in Table 16). The paper's 19M ProntoQA row: compact, step_emb, J = 0."""
        super().__init__()
        self.f, self.K, self.M, self.J = backbone, K, M, J
        self.positions = positions
        self.step_emb = nn.Embedding(max_steps + 1, backbone.d) if step_emb else None
        if self.step_emb is not None:
            nn.init.normal_(self.step_emb.weight, std=0.02)
        d = backbone.d
        self.d = d
        self.W_in, self.W_out = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.role = nn.ParameterDict({r: nn.Parameter(torch.randn(d) * 0.02)
                                      for r in ("step", "lat", "draft", "canv", "prob", "ans")})
        self.pool_q = nn.Parameter(torch.randn(K, d) * 0.02)
        self.draft0 = nn.Parameter(torch.randn(K, d) * 0.02)
        self.halt = nn.Linear(d, 1)
        for m in (self.W_in, self.W_out):
            nn.init.normal_(m.weight, std=0.02)

    @staticmethod
    def ln(x):
        return F.layer_norm(x.float(), x.shape[-1:]).to(x.dtype)

    # ------------------------------------------------------------------ E: encode steps alone
    def encode(self, toks, valid):
        """toks (S, Ls) long = BOS + step tokens, valid (S, Ls). Returns z (S, K, d)."""
        S, Ls = toks.shape
        h = self.f.emb(toks) + self.role["step"]
        pos = torch.arange(Ls, device=toks.device)[None].expand(S, -1)
        hs = self.f.states(h, pos, causal_mask(valid), drop=False)
        att = (self.pool_q.to(hs.dtype) @ hs.transpose(1, 2)) / math.sqrt(self.d)  # (S, K, Ls)
        att = att.float().masked_fill(~valid[:, None, :], float("-inf")).softmax(-1).to(hs.dtype)
        return self.ln(att @ hs)

    # ------------------------------------------------------------------ P: predictor pass over all steps
    def predict(self, x, xvalid, ctx, delta):
        """x (B, Lx) prompt tokens, xvalid (B, Lx); ctx (B, T, K, d) committed context latents z_0..z_{T-1} (whatever
        they are: gold, predicted, mixed); delta (B,) position jitter. Returns zhat (B, T, K, d) after M passes,
        p_done logits (B, T), and the first pass's zhat (for SIGReg / nothing else)."""
        B, Lx = x.shape
        T, K, d = ctx.shape[1], self.K, self.d
        dev = x.device
        ex = self.f.emb(x) + self.role["prob"]
        lat = self.W_in(ctx) + self.role["lat"]  # (B, T, K, d); context slot j holds step j
        if self.step_emb is not None:
            idx = torch.arange(T + 1, device=dev)
            lat = lat + self.step_emb(idx[:T])[None, :, None]
        # layout: x | L_0 D_1 | L_1 D_2 | ... | L_{T-1} D_T
        blk = 2 * K
        L = Lx + T * blk
        isD = torch.zeros(L, dtype=torch.bool, device=dev)
        bid = torch.full((L,), -1, dtype=torch.long, device=dev)
        for t in range(T):
            s = Lx + t * blk + K
            isD[s:s + K] = True
            bid[s:s + K] = t
        valid = torch.cat((xvalid, torch.ones(B, T * blk, dtype=torch.bool, device=dev)), 1)
        m = causal_mask(valid)
        foreign = isD[None, :] & (bid[None, :] != bid[:, None])  # (L, L): key is a draft of another block
        m = m & ~foreign[None]
        m = m | torch.eye(L, dtype=torch.bool, device=dev)[None]
        xlen = xvalid.sum(1)
        slot = torch.arange(K, device=dev).repeat(2 * T)
        if self.positions == "compact":  # L_j at |x| + j*K + k, D_t at |x| + t*K + k
            stepi = torch.stack((torch.arange(T, device=dev), torch.arange(1, T + 1, device=dev)), 1)
            slot = slot + K * stepi.repeat_interleave(K, 1).flatten()
        pos = torch.cat((torch.arange(Lx, device=dev)[None].expand(B, -1),
                         (xlen + delta)[:, None] + slot[None]), 1)
        dslots = torch.nonzero(isD).flatten()
        demb = self.step_emb(torch.arange(1, T + 1, device=dev))[None, :, None] if self.step_emb is not None else 0
        draft_in = self.draft0.expand(B, T, K, d) + demb  # pass 1: u^(0) alone (Algorithm 1); e_draft from pass 2
        zhat, first, h = None, None, None
        for mpass in range(self.M):
            seq = torch.cat((lat, draft_in.to(lat.dtype)), 2).reshape(B, T * blk, d)
            hs = self.f.states(torch.cat((ex, seq.to(ex.dtype)), 1), pos, m)
            h = hs[:, dslots].view(B, T, K, d)
            zhat = self.ln(self.W_out(h))
            if first is None:
                first = zhat
            draft_in = self.W_in(zhat) + self.role["draft"] + demb
        done = self.halt(h.mean(2)).squeeze(-1)
        return zhat, done, first

    # ------------------------------------------------------------------ D: decode a step from its latent
    def decode_loss(self, z, canvas):
        """z (S, K, d); canvas (S, Ls) = the step's tokens, then <eos>, padded with <eos> to a fixed width (the paper's
        fixed canvas). Next-token loss averaged over every canvas position, trailing <eos> included (as in the paper)."""
        S, Ls = canvas.shape
        K = self.K
        h = torch.cat(((self.W_in(z) + self.role["lat"]).to(self.f.emb.weight.dtype),
                       self.f.emb(canvas[:, :-1]) + self.role["canv"]), 1)
        v = torch.ones(S, h.shape[1], dtype=torch.bool, device=z.device)
        pos = torch.arange(h.shape[1], device=z.device)[None].expand(S, -1)
        hs = self.f.states(h, pos, causal_mask(v))
        logits = self.f.head(hs[:, K - 1:])  # (S, Ls, V): the last slot predicts canvas[0]
        return F.cross_entropy(logits.float().flatten(0, 1), canvas.flatten())

    @torch.no_grad()
    def decode_greedy(self, z, max_len=32, eos=None):
        """z (S, K, d) -> generated token ids (S, max_len); every row is cut at its first <eos> by the caller."""
        S, K = z.shape[0], self.K
        out = torch.zeros(S, 0, dtype=torch.long, device=z.device)
        lat = (self.W_in(z) + self.role["lat"]).to(self.f.emb.weight.dtype)
        for _ in range(max_len):
            h = torch.cat((lat, self.f.emb(out) + self.role["canv"]), 1)
            v = torch.ones(S, h.shape[1], dtype=torch.bool, device=z.device)
            pos = torch.arange(h.shape[1], device=z.device)[None].expand(S, -1)
            nxt = self.f.head(self.f.states(h, pos, causal_mask(v), drop=False)[:, -1]).argmax(-1)
            out = torch.cat((out, nxt[:, None]), 1)
            if eos is not None and bool((out == eos).any(1).all()):
                break
        return out

    # ------------------------------------------------------------------ R: read the answer out of the latents
    def readout_logits(self, x, xvalid, zhat, ans, p_drop=0.0):
        """x (B, Lx), zhat (B, T, K, d), ans (B, La) answer tokens (teacher forcing). Returns logits predicting ans
        (B, La, V)."""
        B, Lx = x.shape
        T, K, d = zhat.shape[1], self.K, self.d
        dev = x.device
        La = ans.shape[1]
        lat = self.W_in(zhat) + self.role["lat"]
        if self.step_emb is not None:
            lat = lat + self.step_emb(torch.arange(1, T + 1, device=dev))[None, :, None]
        h = torch.cat((self.f.emb(x) + self.role["prob"], lat.reshape(B, T * K, d).to(self.f.emb.weight.dtype),
                       self.f.emb(ans) + self.role["ans"]), 1)
        L = h.shape[1]
        valid = torch.cat((xvalid, torch.ones(B, L - Lx, dtype=torch.bool, device=dev)), 1)
        m = causal_mask(valid)
        if p_drop > 0:
            keep = torch.rand(B, Lx, device=dev) >= p_drop
            m[:, Lx:, :Lx] &= keep[:, None, :]
        xlen = xvalid.sum(1)
        slot = torch.arange(K, device=dev).repeat(T)
        if self.positions == "compact":  # zhat_t at |x| + t*K + k (as in the predictor), the answer after the last
            slot = slot + K * torch.arange(1, T + 1, device=dev).repeat_interleave(K)
        a0 = int(slot.max()) + 1
        pos = torch.cat((torch.arange(Lx, device=dev)[None].expand(B, -1), xlen[:, None] + slot[None],
                         xlen[:, None] + a0 + torch.arange(La, device=dev)[None]), 1)
        hs = self.f.states(h, pos, m)
        return self.f.head(hs[:, Lx + T * K - 1: Lx + T * K - 1 + La])
