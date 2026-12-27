"""Experimental arms for the gpt2jax 1B-token pilot.

Arm B: Muon (NS5-orthogonalized momentum on 2-D block matrices)
Arm C: S^2-LLG trunk (unit-norm 3-vector hidden states, Mobius/Gilbert updates)
Arm D: Loxo-Rel (log-time loxodromic relative attention per head)

All apply functions share the signature (params, x_bl, use_rope) -> logits so
they drop into train_gpt2.make_train_step / compute_macro_loss /
hellaswag_batch_preds via the apply_fn seam.

Conventions (from train_gpt2.py):
  - activations (B, L, E); attention reshapes to (B, L, H, K).
  - params are FP32; casts to the compute dtype happen in train_step, so
    attention implementation is derived from params["toke_ve"].dtype.
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax

from model import MHA, Swiglu, Transformer, apply_rope, _apply_norm


def _attn_impl(dtype):
    if dtype in (jnp.bfloat16, jnp.float16) and jax.default_backend() == "gpu":
        return "cudnn"
    return None


# ---------------------------------------------------------------------------
# Arm B: Muon


def newton_schulz5(b, steps=5):
    """Approximately orthogonalize a matrix batch (..., m, n) in fp32.

    Quintic Newton-Schulz iteration (coefficients from Keller Jordan's Muon).
    """
    a = b.astype(jnp.float32)
    transpose = a.shape[-2] > a.shape[-1]
    if transpose:
        a = jnp.swapaxes(a, -2, -1)
    a = a / (jnp.linalg.norm(a, axis=(-2, -1), keepdims=True) + 1e-7)
    x = a
    a1, b1, c1 = 3.4445, -4.7750, 2.0315  # Jordan's quintic; same coeffs every step
    for _ in range(steps):
        aa = x @ jnp.swapaxes(x, -2, -1)
        x = a1 * x + (b1 * aa + c1 * (aa @ aa)) @ x
    if transpose:
        x = jnp.swapaxes(x, -2, -1)
    return x.astype(b.dtype)


class MuonAdamW:
    """AdamW (masked, decoupled wd) + Muon branch on 2-D block matrices.

    update(grads, state, params) -> (updates, state), matching the optax
    protocol used by train_gpt2.make_train_step (which already averages grads
    across the macro-step). Momentum is FP32 (beta=0.95); the Muon branch runs
    NS5 on momentum, rescaled by sqrt(max(shape)) so entries have unit RMS,
    matching AdamW's per-entry scale; both branches use the same lr schedule.
    1-D leaves (biases, norms, omega/gamma) and the embedding use AdamW only.
    Global-norm clipping (1.0) is applied before both branches.
    """

    def __init__(self, schedule_fn, momentum=0.95, ns_steps=5, clip=1.0, muon_scale=1.0):
        self.schedule_fn = schedule_fn
        self.momentum = momentum
        self.ns_steps = ns_steps
        self.clip = clip
        self.muon_scale = muon_scale

    def init(self, params):
        mask = jax.tree.map(lambda x: x.ndim >= 2, params)
        self._adamw = optax.adamw(learning_rate=self.schedule_fn, b1=0.9, b2=0.95,
                                  weight_decay=0.1, mask=mask)
        return {
            "inner": self._adamw.init(params),
            "mom": jax.tree.map(jnp.zeros_like, params),
            "step": jnp.zeros((), jnp.int32),
        }

    def update(self, grads, state, params):
        step = state["step"] + 1
        lr = self.schedule_fn(step)
        mom = jax.tree.map(
            lambda m, g: self.momentum * m + (1.0 - self.momentum) * g,
            state["mom"], grads,
        )
        sq = sum(jnp.sum(g * g) for g in jax.tree.leaves(grads))
        scale = jnp.minimum(1.0, self.clip / (jnp.sqrt(sq) + 1e-6))
        grads_c = jax.tree.map(lambda g: g * scale, grads)
        upd_a, inner_state = self._adamw.update(grads_c, state["inner"], params)

        def merge(pth, m, a):
            keys = [getattr(k, "key", k) for k in pth]
            in_blocks = "blocks" in keys
            name = str(keys[-1]) if keys else ""
            is_bias = name in ("b_e", "bq_hk", "bk_hk", "bv_hk")
            if in_blocks and not is_bias and m.ndim in (2, 3) and m.shape[0] > 1:
                if m.ndim == 3:  # attention weights (e, h, k) -> (e, h*k) fused
                    m2 = m.reshape(m.shape[0], -1)
                    o = newton_schulz5(m2, steps=self.ns_steps) * jnp.sqrt(max(m2.shape)) * lr * self.muon_scale
                    return o.reshape(m.shape)
                return newton_schulz5(m, steps=self.ns_steps) * jnp.sqrt(max(m.shape)) * lr * self.muon_scale
            return a

        upd = jax.tree.map_with_path(merge, mom, upd_a)
        return upd, {"inner": inner_state, "mom": mom, "step": step}


# ---------------------------------------------------------------------------
# Arm C: S^2-LLG trunk


def normalize_s2(z):
    """Unit-norm each 3-vector spinor of z (last axis grouped in 3s)."""
    s = z.reshape(*z.shape[:-1], -1, 3)
    n = jnp.linalg.norm(s, axis=-1, keepdims=True) + 1e-6
    return (s / n).reshape(z.shape)


def normalize_rows(z):
    """Unit-norm each full E-vector row (cosine-head normalization)."""
    return z * jax.lax.rsqrt(jnp.sum(z * z, axis=-1, keepdims=True) + 1e-6)


def llg_step(s_ble, b_ble, omega_h, gamma_h, u_max=1.25):
    """Möbius boost (Gilbert precession + damping) on unit 3-vector states.

    s' = D(o) * ((p0^2 - |p|^2) s_rot + 2 (p·s_rot + p0) p) / |p0^2 + |p|^2 + 2 p0 (p·s_rot)|
    with s_rot the exact SO(3) Möbius boost by rapidity cw = softplus(omega)/2.
    Returns s with the same shape as s_ble (unit-norm up to fp error).
    """
    s = s_ble.reshape(*s_ble.shape[:-1], -1, 3)
    bf = b_ble.reshape(*s_ble.shape[:-1], -1, 3).astype(s.dtype)
    b2 = jnp.sum(bf * bf, axis=-1, keepdims=True)
    cw = 0.5 * jax.nn.softplus(omega_h).astype(s.dtype)[..., None]
    r = (cw * jax.lax.rsqrt(1.0 + (cw * cw * b2) / (u_max * u_max))) * bf
    r2 = jnp.sum(r * r, axis=-1, keepdims=True)
    rxs = jnp.cross(r, s)
    s_rot = s + (2.0 / (1.0 + r2)) * (rxs + jnp.cross(r, rxs))
    g = (0.8 * jax.nn.sigmoid(gamma_h)).astype(s.dtype)[..., None]
    p = (g * jax.lax.rsqrt(1.0 + b2)) * bf
    p2 = jnp.sum(p * p, axis=-1, keepdims=True)
    p0 = 1.0 + 0.25 * p2
    ps = jnp.sum(p * s_rot, axis=-1, keepdims=True)
    num = (p0 * p0 - p2) * s_rot + 2.0 * (ps + p0) * p
    den = (p0 * p0 + p2) + 2.0 * p0 * ps
    return (num / den).reshape(s_ble.shape)


def init_s2_params(params):
    """Convert a standard params dict to the S^2-LLG trunk (in place).

    Drops block ln1/ln2 and final lf (states stay unit-norm), adds per-head
    omega/gamma initialized logit-style so step 0 is near-identity, and adds
    logit_scale for the untied normalized head.
    """
    h_s = params["toke_ve"].shape[1] // 3  # spinors per state vector, not attention heads
    for blk in params["blocks"]:
        del blk["ln1"], blk["ln2"]
        blk["omega_a"] = jnp.full((h_s,), -1.0)
        blk["gamma_a"] = jnp.full((h_s,), -2.0)
        blk["omega_m"] = jnp.full((h_s,), -1.0)
        blk["gamma_m"] = jnp.full((h_s,), -2.0)
    del params["lf"]
    params["logit_scale"] = jnp.array(12.0)
    return params


def s2_apply(params, x_bl, use_rope=False):
    """Forward pass of the S^2-LLG trunk. x_bl: (B, L) int tokens."""
    compute_dtype = params["toke_ve"].dtype
    s = normalize_s2(jnp.take(params["toke_ve"], x_bl, axis=0))
    for blk in params["blocks"]:
        ap = blk["attn"]
        q = jnp.einsum("ble,ehk->blhk", s, ap["wq_ehk"]) + ap["bq_hk"][None, None]
        k = jnp.einsum("ble,ehk->blhk", s, ap["wk_ehk"]) + ap["bk_hk"][None, None]
        v = jnp.einsum("ble,ehk->blhk", s, ap["wv_ehk"]) + ap["bv_hk"][None, None]
        if use_rope:
            q = apply_rope(q)
            k = apply_rope(k)
        val = jax.nn.dot_product_attention(q, k, v, is_causal=True,
                                           implementation=_attn_impl(compute_dtype))
        b_attn = jnp.einsum("blhk,hke->ble", val, ap["wo_hke"]) + ap["b_e"]
        s = normalize_s2(llg_step(s, b_attn, blk["omega_a"], blk["gamma_a"]))
        b_mix = Swiglu.apply(blk["ffn"], s)
        s = normalize_s2(llg_step(s, b_mix, blk["omega_m"], blk["gamma_m"]))
    logits = params["logit_scale"] * jnp.einsum(
        "ble,ve->blv", normalize_rows(s), normalize_rows(params["toke_ve"])
    )
    return logits


# ---------------------------------------------------------------------------
# Arm D: Loxo-Rel (log-time loxodromic relative attention)


def loxo_alpha_init(n_heads, lo=0.25, hi=4.0):
    """Log-spaced per-head rotation rates: slow (RoPE-like) to fast heads."""
    return jnp.linspace(np.log(lo), np.log(hi), n_heads)


def loxo_scores(q_blhk, k_blhk, alpha_h, i_offset=0):
    """Relative-rotation scores with log-time loxodromic dilation.

    Exact 2-plane rotation gives
        <R(eta) q_i, k_j> = cos(eta) (A + B) + sin(eta) (C - D)
    with A=<q1,k1>, B=<q2,k2>, C=<q1,k2>, D=<q2,k1>, and
    eta(h,i,j) = alpha_h * log((1+i)/(1+j)) for causal j <= i
    (i is the global query position, i_offset added to local indices).
    Four GEMMs; query tiles keep the (B,H,lq,lk) temporaries small.
    """
    lq, lk = q_blhk.shape[1], k_blhk.shape[1]
    d = q_blhk.shape[-1]
    d2 = d // 2
    qi = jnp.transpose(q_blhk, (0, 2, 1, 3))  # (B,H,lq,d)
    ki = jnp.transpose(k_blhk, (0, 2, 1, 3))  # (B,H,lk,d)
    q1, q2 = qi[..., :d2], qi[..., d2:]
    k1, k2 = ki[..., :d2], ki[..., d2:]
    a = jnp.einsum("bhik,bhjk->bhij", q1, k1)
    bb = jnp.einsum("bhik,bhjk->bhij", q2, k2)
    c = jnp.einsum("bhik,bhjk->bhij", q1, k2)
    dd = jnp.einsum("bhik,bhjk->bhij", q2, k1)
    q_logs = jnp.log1p(jnp.arange(lq, dtype=jnp.float32) + jnp.asarray(i_offset, jnp.float32))
    k_logs = jnp.log1p(jnp.arange(lk, dtype=jnp.float32))
    dt = q_logs[:, None] - k_logs[None, :]                   # (lq,lk), >=0 causal
    eta = alpha_h[None, :, None, None] * jnp.where(dt > 0, dt, 0.0)[None, None]
    ch = jnp.cos(eta).astype(a.dtype)
    sh = jnp.sin(eta).astype(a.dtype)
    return (ch * (a + bb) + sh * (c - dd)) / jnp.sqrt(d)


class LoxoRelMHA(MHA):
    """MHA whose attention scores use log-time loxodromic relative rotation."""

    @staticmethod
    def init(key, h, e, layers):
        params = MHA.init(key, h, e, layers)
        params["alpha_h"] = loxo_alpha_init(h)
        return params

    QC = 128  # query-tile size; keeps (B,H,*,L) temporaries ~100 MB instead of full L^2

    @staticmethod
    def apply(params, x_ble, rope=False):
        q = jnp.einsum("ble,ehk->blhk", x_ble, params["wq_ehk"]) + params["bq_hk"][None, None, :, :]
        k = jnp.einsum("ble,ehk->blhk", x_ble, params["wk_ehk"]) + params["bk_hk"][None, None, :, :]
        v = jnp.einsum("ble,ehk->blhk", x_ble, params["wv_ehk"]) + params["bv_hk"][None, None, :, :]
        if rope:
            q = apply_rope(q)
            k = apply_rope(k)
        b, l, h, d = q.shape
        qc = LoxoRelMHA.QC
        lp = ((l + qc - 1) // qc) * qc
        pad = lp - l
        if pad:
            q = jnp.pad(q, ((0, 0), (0, pad), (0, 0), (0, 0)))
            k = jnp.pad(k, ((0, 0), (0, pad), (0, 0), (0, 0)))
            v = jnp.pad(v, ((0, 0), (0, pad), (0, 0), (0, 0)))
        idx = jnp.arange(lp)
        causal = (idx[None, :] <= idx[:, None]) & (idx < l)[None, :]  # (lp, lp)
        v_t = jnp.transpose(v, (0, 2, 1, 3))                          # (B,H,lp,d)
        n_tiles = lp // qc
        q5 = q.reshape(b, n_tiles, qc, h, d)
        c5 = causal.reshape(n_tiles, qc, lp)

        def body(carry, t):
            lo = t * qc
            qt = jnp.take(q5, t, axis=1)                               # (B,qc,H,d)
            sc = loxo_scores(qt, k, params["alpha_h"], i_offset=lo)
            m = jnp.take(c5, t, axis=0)                                # (qc, lp)
            sc = jnp.where(m[None, None], sc, -jnp.inf)
            at = jax.nn.softmax(sc.astype(jnp.float32), axis=-1).astype(v.dtype)
            vals = jnp.einsum("bhij,bhjd->bhid", at, v_t)              # (B,H,qc,d)
            return carry, vals

        tiles = jnp.arange(n_tiles)
        out_t = jax.lax.scan(body, None, tiles)[1]                     # (T,B,H,qc,d)
        out = (out_t.transpose(1, 0, 3, 2, 4).reshape(b, lp, h, d))[:, :l]
        o = jnp.einsum("blhk,hke->ble", out, params["wo_hke"]) + params["b_e"]
        return o.astype(x_ble.dtype)


def loxo_apply(params, x_bl, use_rope=False):
    """Full forward with LoxoRelMHA blocks (params carry alpha_h per block)."""
    o = jnp.take(params["toke_ve"], x_bl, axis=0)
    for blk in params["blocks"]:
        y = _apply_norm(blk["ln1"], o)
        o = o + LoxoRelMHA.apply(blk["attn"], y, use_rope)
        o = o + Swiglu.apply(blk["ffn"], _apply_norm(blk["ln2"], o))
    o = _apply_norm(params["lf"], o)
    return jnp.einsum("ble,ve->blv", o, params["toke_ve"])
