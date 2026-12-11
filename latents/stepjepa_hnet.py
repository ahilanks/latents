"""StepJEPA (arXiv 2611.40377) on a pretrained byte-level H-Net: the paper's four roles on one shared backbone, with
the same interface as latents/stepjepa_tf.StepJEPA so scripts/stepjepa_repro.py's loss and evaluation run unchanged.

Where each role lives in the H-Net (plan from the Gemini reviewer, 2026-12-10, logs/neon/review_e.md):
  E  encode one step alone: BOS + step bytes (+ e_step) through the whole H-Net (byte encoder -> learned cuts -> main
     network -> byte decoder); K attention-pooling queries over the byte decoder's final states, parameter-free LN.
     z_t is (K, D0 = 256).
  P  predictor: question bytes (+ e_prob) -> byte encoder -> cuts -> question chunks; the main network (T7) alone runs
     [question chunks | L_0 D_1 | L_1 D_2 | ...] with L_t = W_in z_t + e_lat and private draft slots D_t
     (block-causal: no slot sees another step's drafts); zhat_t = LN(W_out h_t), halting from the mean draft state.
  D  step decoder: [W_in z + e_lat] prefix in the main network, then the canvas bytes BOS + canvas[:-1] (+ e_canv) as
     chunks (cuts forced at bytes 0 and 1, so BOS is its own chunk and canvas[0] comes only from z), byte decoder.
  R  answer readout: [question chunks | W_in zhat_1..T + e_lat | answer chunks] in the main network; the answer bytes
     BOS + answer[:-1] (+ e_ans) are a separate byte sequence (fresh byte encoder, cuts forced at 0 and 1), so the
     answer reaches the question only through the main network, as the paper's answer tokens reach x only by attention.
The latent and draft slots never pass the router or the dechunker. The main network runs through an SDPA loop over
its own layers (latents/rollout.py's pattern) so it can take the block-causal masks and arbitrary RoPE positions.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from hnet.modules.dc import RoutingModuleOutput
from torch.nn.attention import SDPBackend, sdpa_kernel

from latents.stepjepa_tf import causal_mask

BOS = 254


def rotary_at(x, pos, inv_freq, rd):
    """Non-interleaved rotary on the first rd dims at given positions; x (B, M, H, hd), pos (B, M)."""
    f = pos.float()[..., None] * inv_freq.float()  # (B, M, rd/2)
    cos, sin = f.cos()[:, :, None, :].to(x.dtype), f.sin()[:, :, None, :].to(x.dtype)
    x1, x2, rest = x[..., : rd // 2], x[..., rd // 2: rd], x[..., rd:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest), dim=-1)


class HNetStepJEPA(nn.Module):
    def __init__(self, model, K=2, M=2, J=32, positions="shared", step_emb=False, max_steps=16, N=None):
        """N: the H-Net's target compression; when given, every question pass (predictor, readout) records the H-Net
        ratio loss of its cuts in self.ratio_terms (the trainer adds alpha x their mean and clears the list), so the
        question keeps its cuts (Gemini reviewer, logs/neon/review_g.md)."""
        super().__init__()
        self.N, self.ratio_terms = N, []
        self.m = model
        bb = model.backbone
        self.bb, self.inner = bb, bb.main_network
        self.iso = self.inner.main_network
        assert all(a in "tT" for a in self.iso.arch_full), "attention-only main network"
        self.D0 = model.embeddings.weight.shape[1]
        self.D1 = self.D0 + (0 if self.inner.pad_dimension is None else self.inner.pad_dimension.shape[-1])
        self.K, self.M, self.J, self.positions = K, M, J, positions
        self.d = self.D0  # latent width (what the repro script's loss/eval reshape by)
        d0, d1 = self.D0, self.D1
        self.step_emb = nn.Embedding(max_steps + 1, d1) if step_emb else None
        if self.step_emb is not None:
            nn.init.normal_(self.step_emb.weight, std=0.02)
        self.W_in, self.W_out = nn.Linear(d0, d1, bias=False), nn.Linear(d1, d0, bias=False)
        for lin in (self.W_in, self.W_out):
            nn.init.normal_(lin.weight, std=0.02)
        # byte-level role embeddings start at zero: at update 0 the H-Net cuts every byte sequence exactly as before
        self.role_b = nn.ParameterDict({r: nn.Parameter(torch.zeros(d0)) for r in ("step", "canv", "prob", "ans")})
        self.role = nn.ParameterDict({r: nn.Parameter(torch.randn(d1) * 0.02) for r in ("lat", "draft")})
        self.pool_q = nn.Parameter(torch.randn(K, d0) * 0.02)
        self.draft0 = nn.Parameter(torch.randn(K, d1) * 0.02)
        self.halt = nn.Linear(d1, 1)

    def new_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("m.")]

    @staticmethod
    def ln(x):
        return F.layer_norm(x.float(), x.shape[-1:]).to(x.dtype)

    def pad(self, v):
        p = self.inner.pad_dimension
        # no cast of the pad vector: as forward_lm, bf16 chunks + fp32 pad promote to fp32 (review n)
        return v if p is None else torch.cat((v, p.expand(*v.shape[:-1], -1)), -1)

    # ------------------------------------------------------------------ main network with any mask / positions
    def t7(self, h, pos, mask):
        """h (B, M, D1) inputs, pos (B, M) long, mask (B, M, M) bool (query, key). Returns final-norm states (B, M, D1)."""
        B, M, _ = h.shape
        Mp = (M + 15) // 16 * 16  # aligned length for the memory-efficient kernel; padding rows see only themselves
        if Mp != M:
            h = F.pad(h, (0, 0, 0, Mp - M))
            pos = F.pad(pos, (0, Mp - M))
            mm = torch.zeros(B, Mp, Mp, dtype=torch.bool, device=h.device)
            mm[:, :M, :M] = mask
            mm[:, torch.arange(M, Mp), torch.arange(M, Mp)] = True
            mask = mm
        am = mask[:, None]
        res, hcur = None, h
        for blk in self.iso.layers:
            hcur, res = blk.norm1(hcur, residual=res, prenorm=True, residual_in_fp32=True)
            mx = blk.mixer
            q, k, v = mx.Wqkv(hcur).view(B, Mp, 3, -1, mx.head_dim).unbind(2)
            if mx.rotary_emb_dim > 0:
                q = rotary_at(q, pos, mx.rotary_emb.inv_freq, mx.rotary_emb_dim)
                k = rotary_at(k, pos, mx.rotary_emb.inv_freq, mx.rotary_emb_dim)
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION if h.is_cuda else SDPBackend.MATH):
                o = F.scaled_dot_product_attention(q.transpose(1, 2), k.to(q.dtype).transpose(1, 2),
                                                   v.to(q.dtype).transpose(1, 2), attn_mask=am)
            hcur = mx.out_proj(o.transpose(1, 2).reshape(B, Mp, -1))
            if blk.mlp is not None:
                hcur, res = blk.norm2(hcur, residual=res, prenorm=True, residual_in_fp32=True)
                hcur = blk.mlp(hcur)
        z = self.iso.rmsnorm(hcur, residual=res, prenorm=False, residual_in_fp32=True)
        return z[:, :M]

    # ------------------------------------------------------------------ byte side
    def chunks(self, x, valid, role, force_first=False, track=False):
        """x (B, L) bytes, valid (B, L), role (D0,). Byte encoder -> learned cuts (forced at bytes 0 and 1 when
        force_first) -> chunks. Returns a context dict and padded chunk inputs (B, Mc, D0) with chunk validity."""
        B, L = x.shape
        dev = x.device
        e = self.m.embeddings(x) + role.to(self.m.embeddings.weight.dtype)
        cu = torch.arange(B + 1, device=dev, dtype=torch.int32) * L
        h = self.bb.encoder(e.flatten(0, 1), cu_seqlens=cu, max_seqlen=L)
        bp = self.bb.routing_module(h, cu_seqlens=cu)
        if force_first:
            f = torch.zeros(B, L, dtype=torch.bool, device=dev)
            f[:, :2] = True
            f = f.flatten()
            one = torch.tensor([0.0, 1.0], device=dev, dtype=bp.boundary_prob.dtype)
            bp = RoutingModuleOutput(boundary_prob=torch.where(f[:, None], one, bp.boundary_prob),
                                     boundary_mask=bp.boundary_mask | f,
                                     selected_probs=torch.where(f[:, None], torch.ones_like(bp.selected_probs),
                                                                bp.selected_probs))
        if track and self.N is not None and self.training:
            from latents.models import ratio_loss
            self.ratio_terms.append(ratio_loss(bp, self.N, keep=valid.flatten()))
        hc, cu1, _, _ = self.bb.chunk_layer(h, bp.boundary_mask, cu)
        idx = bp.boundary_mask.view(B, L).nonzero()  # (T1, 2) row-major = packed chunk order
        row = idx[:, 0]
        lens = (cu1[1:] - cu1[:-1]).long()
        cpos = torch.arange(hc.shape[0], device=dev) - cu1[:-1].long()[row]
        Mc = int(lens.max())
        hp = hc.new_zeros(B, Mc, hc.shape[-1])
        hp[row, cpos] = hc
        cv = torch.zeros(B, Mc, dtype=torch.bool, device=dev)
        cv[row, cpos] = valid[row, idx[:, 1]]
        ctx = dict(x=x, h=h, bp=bp, cu=cu, cu1=cu1, row=row, cpos=cpos, L=L)
        return ctx, hp, cv

    def bytes_out(self, c, zc):
        """zc (B, Mc, D0) main-network outputs at the chunks of c -> byte decoder final states (B, L, D0)."""
        bp = c["bp"]
        src = zc[c["row"], c["cpos"]]
        residual = self.bb.residual_proj(c["h"].to(self.bb.residual_proj.weight.dtype))
        out = self.bb.dechunk_layer(src.to(c["h"].dtype), bp.boundary_mask, bp.boundary_prob, c["cu1"])
        hd = self.bb.residual_func(out.to(residual.dtype), residual, bp.selected_probs).to(out.dtype)
        if getattr(self.m, "dec_emb", None) is not None:
            hd = hd + self.m.dec_emb(c["x"]).flatten(0, 1).to(hd.dtype)
        hd = self.bb.decoder(hd, cu_seqlens=c["cu"], max_seqlen=c["L"])
        return hd.view(c["x"].shape[0], c["L"], -1)

    # ------------------------------------------------------------------ E
    def encode(self, toks, valid):
        """toks (S, Ls) = BOS + step bytes (0-padded), valid (S, Ls). Returns z (S, K, D0)."""
        c, hp, cv = self.chunks(toks, valid, self.role_b["step"])
        S, Mc = cv.shape
        pos = torch.arange(Mc, device=toks.device)[None].expand(S, -1)
        zc = self.t7(self.pad(hp), pos, causal_mask(cv))[..., : self.D0]
        hs = self.bytes_out(c, zc)
        att = (self.pool_q.to(hs.dtype) @ hs.transpose(1, 2)) / math.sqrt(self.D0)
        att = att.float().masked_fill(~valid[:, None, :], float("-inf")).softmax(-1).to(hs.dtype)
        return self.ln(att @ hs)

    def _lat(self, z):
        return self.W_in(z.to(self.W_in.weight.dtype)) + self.role["lat"]

    # ------------------------------------------------------------------ P
    def predict(self, x, xvalid, ctx, delta):
        """x (B, Lx) question bytes (BOS first), xvalid; ctx (B, T, K, D0) context latents z_0..z_{T-1}; delta (B,).
        Returns zhat (B, T, K, D0), done logits (B, T), the first pass's zhat."""
        c, hq, qv = self.chunks(x, xvalid, self.role_b["prob"], track=True)
        B, Lx = qv.shape
        T, K, d1 = ctx.shape[1], self.K, self.D1
        dev = x.device
        ex = self.pad(hq)
        lat = self._lat(ctx)
        demb = 0
        if self.step_emb is not None:
            idx = torch.arange(T + 1, device=dev)
            lat = lat + self.step_emb(idx[:T])[None, :, None]
            demb = self.step_emb(idx[1:])[None, :, None]
        blk = 2 * K
        L = Lx + T * blk
        isD = torch.zeros(L, dtype=torch.bool, device=dev)
        bid = torch.full((L,), -1, dtype=torch.long, device=dev)
        for t in range(T):
            s = Lx + t * blk + K
            isD[s:s + K] = True
            bid[s:s + K] = t
        valid = torch.cat((qv, torch.ones(B, T * blk, dtype=torch.bool, device=dev)), 1)
        m = causal_mask(valid) & ~(isD[None, :] & (bid[None, :] != bid[:, None]))[None]
        m = m | torch.eye(L, dtype=torch.bool, device=dev)[None]
        xlen = qv.sum(1)
        slot = torch.arange(K, device=dev).repeat(2 * T)
        if self.positions == "compact":
            stepi = torch.stack((torch.arange(T, device=dev), torch.arange(1, T + 1, device=dev)), 1)
            slot = slot + K * stepi.repeat_interleave(K, 1).flatten()
        pos = torch.cat((torch.arange(Lx, device=dev)[None].expand(B, -1), (xlen + delta)[:, None] + slot[None]), 1)
        dslots = torch.nonzero(isD).flatten()
        draft_in = self.draft0.expand(B, T, K, d1) + demb
        zhat, first, h = None, None, None
        for _ in range(self.M):
            seq = torch.cat((lat, draft_in.to(lat.dtype)), 2).reshape(B, T * blk, d1)
            hs = self.t7(torch.cat((ex, seq.to(ex.dtype)), 1), pos, m)
            h = hs[:, dslots].view(B, T, K, d1)
            zhat = self.ln(self.W_out(h.to(self.W_out.weight.dtype)))
            if first is None:
                first = zhat
            draft_in = self.W_in(zhat) + self.role["draft"] + demb
        # LayerNorm on the halting input: the main network's final state is large (its norm weight ~32), so an
        # unnormalised input made every wrong halting decision a gradient spike (Gemini reviewer, review j)
        # ... and scaled to unit length (LN alone leaves norm sqrt(D1) ~ 23; review m)
        done = self.halt((self.ln(h.mean(2)) / math.sqrt(self.D1)).to(self.halt.weight.dtype)).squeeze(-1)
        return zhat, done, first

    # ------------------------------------------------------------------ D
    def _decode_logits(self, z, inp):
        """z (S, K, D0); inp (S, n) = BOS + canvas prefix. Logits (S, n, 256): position i predicts canvas[i]."""
        S, n = inp.shape
        K = self.K
        c, hp, cv = self.chunks(inp, torch.ones_like(inp, dtype=torch.bool), self.role_b["canv"], force_first=True)
        Mc = cv.shape[1]
        h = torch.cat((self._lat(z).to(hp.dtype), self.pad(hp)), 1)
        v = torch.cat((torch.ones(S, K, dtype=torch.bool, device=z.device), cv), 1)
        pos = torch.arange(K + Mc, device=z.device)[None].expand(S, -1)
        zc = self.t7(h, pos, causal_mask(v))[:, K:, : self.D0]
        return self.m.lm_head(self.bytes_out(c, zc))

    def decode_loss(self, z, canvas):
        """canvas (S, Ls): step bytes, then eos-padding; next-byte loss over every canvas position (paper)."""
        inp = torch.cat((torch.full_like(canvas[:, :1], BOS), canvas[:, :-1]), 1)
        lg = self._decode_logits(z, inp)
        return F.cross_entropy(lg.float().flatten(0, 1), canvas.flatten())

    @torch.no_grad()
    def decode_greedy(self, z, max_len=16, eos=None):
        S = z.shape[0]
        out = torch.zeros(S, 0, dtype=torch.long, device=z.device)
        for _ in range(max_len):
            inp = torch.cat((torch.full((S, 1), BOS, dtype=torch.long, device=z.device), out), 1)
            nxt = self._decode_logits(z, inp)[:, -1].argmax(-1)
            out = torch.cat((out, nxt[:, None]), 1)
            if eos is not None and bool((out == eos).any(1).all()):
                break
        return out

    # ------------------------------------------------------------------ R
    def readout_logits(self, x, xvalid, zhat, ans, p_drop=0.0):
        """x (B, Lx) question bytes, zhat (B, T, K, D0), ans (B, La) answer bytes (teacher forcing): logits (B, La, 256),
        position j predicting ans[j] (the answer's bytes enter as BOS + ans[:-1])."""
        cq, hq, qv = self.chunks(x, xvalid, self.role_b["prob"], track=True)
        B, Lx = qv.shape
        T, K = zhat.shape[1], self.K
        dev = x.device
        inp = torch.cat((torch.full_like(ans[:, :1], BOS), ans[:, :-1]), 1)
        ca, ha, av = self.chunks(inp, torch.ones_like(inp, dtype=torch.bool), self.role_b["ans"], force_first=True)
        Ma = av.shape[1]
        lat = self._lat(zhat)
        if self.step_emb is not None:
            lat = lat + self.step_emb(torch.arange(1, T + 1, device=dev))[None, :, None]
        h = torch.cat((self.pad(hq), lat.reshape(B, T * K, -1).to(hq.dtype), self.pad(ha)), 1)
        valid = torch.cat((qv, torch.ones(B, T * K, dtype=torch.bool, device=dev), av), 1)
        m = causal_mask(valid)
        if p_drop > 0:
            keep = torch.rand(B, Lx, device=dev) >= p_drop
            m[:, Lx:, :Lx] &= keep[:, None, :]
        xlen = qv.sum(1)
        slot = torch.arange(K, device=dev).repeat(T)
        if self.positions == "compact":
            slot = slot + K * torch.arange(1, T + 1, device=dev).repeat_interleave(K)
        a0 = int(slot.max()) + 1
        pos = torch.cat((torch.arange(Lx, device=dev)[None].expand(B, -1), xlen[:, None] + slot[None],
                         xlen[:, None] + a0 + torch.arange(Ma, device=dev)[None]), 1)
        zc = self.t7(h, pos, m)[:, Lx + T * K:, : self.D0]
        return self.m.lm_head(self.bytes_out(ca, zc))
