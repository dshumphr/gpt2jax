import jax
import jax.numpy as jnp
from typing import Dict, Any

#jax.config.update("jax_debug_nans", True)
def check_nan(tensor, name):
    if jnp.isnan(tensor).any():
        print(f"NaN detected in {name}")
        print(tensor)

class Transformer:
    @staticmethod
    def init(key, v, h, e, n, l, use_rmsnorm=False, use_swiglu=False):
        key, subkey = jax.random.split(key)
        toke_ve = jax.random.normal(subkey, (v, e)) * 0.02
        
        key, subkey = jax.random.split(key)
        pose_le = jax.random.normal(subkey, (l, e)) * 0.02
        
        key, *block_keys = jax.random.split(key, n + 1)
        blocks = [Block.init(block_keys[i], h, e, n, use_rmsnorm, use_swiglu) for i in range(n)]
        key, lf_key = jax.random.split(key)
        lf = RMSNorm.init(lf_key, e) if use_rmsnorm else LayerNorm.init(lf_key, e)
        
        return {
            'toke_ve': toke_ve,
            'pose_le': pose_le,
            'blocks': blocks,
            'lf': lf,
        }

    @staticmethod
    def apply(params, x_bl, use_rope=False):
        tokemb_ble = jnp.take(params['toke_ve'], x_bl, axis=0)
        if not use_rope:
            posemb_ble = jnp.take(params['pose_le'], jnp.arange(x_bl.shape[1]), axis=0)
            emb_ble = tokemb_ble + posemb_ble
        else:
            emb_ble = tokemb_ble
        o_ble = emb_ble
        for i, block_params in enumerate(params['blocks']):
            o_ble = Block.apply(block_params, o_ble, use_rope)
        o_ble = _apply_norm(params['lf'], o_ble)
        logits_blv = jnp.einsum('ble,ve->blv', o_ble, params['toke_ve'])
        return logits_blv

def _apply_norm(norm_params, x_ble):
    if isinstance(norm_params, dict) and 'beta_e' in norm_params:
        return LayerNorm.apply(norm_params, x_ble)
    return RMSNorm.apply(norm_params, x_ble)

def apply_rope(x_blhd, dim=None, base=10000.0):
    _, l, _, d = x_blhd.shape
    if dim is None:
        dim = d
    position = jnp.arange(l, dtype=jnp.float32)[None, :, None, None]
    inv_freq = jnp.exp(jnp.arange(0, dim, 2, dtype=jnp.float32) * -(jnp.log(base) / dim))
    angles = position * inv_freq[None, None, None, :]
    cos = jnp.cos(angles).astype(x_blhd.dtype)
    sin = jnp.sin(angles).astype(x_blhd.dtype)
    x1 = x_blhd[..., :dim // 2]
    x2 = x_blhd[..., dim // 2:dim]
    rotated = jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
    if dim < d:
        return jnp.concatenate([rotated, x_blhd[..., dim:]], axis=-1)
    return rotated

class MHA:
    @staticmethod
    def init(key, h, e, layers):
        key, *subkeys = jax.random.split(key, 5)
        return {
            'wq_ehk': jax.random.normal(subkeys[0], (e, h, e//h)) * 0.02,
            'wk_ehk': jax.random.normal(subkeys[1], (e, h, e//h)) * 0.02,
            'wv_ehk': jax.random.normal(subkeys[2], (e, h, e//h)) * 0.02,
            'wo_hke': jax.random.normal(subkeys[3], (h, e//h, e)) * 0.02 / jnp.sqrt(2 * layers),
            'b_e': jnp.zeros(e),
            'bq_hk': jnp.zeros((h, e//h)),
            'bk_hk': jnp.zeros((h, e//h)),
            'bv_hk': jnp.zeros((h, e//h))
        }

    @staticmethod
    def apply(params, x_ble, rope=False):
        """
        q_blhk = jnp.einsum('ble,ehk->blhk', x_ble, params['wq_ehk']) + params['bq_hk'][None, None, :, :]
        k_blhk = jnp.einsum('ble,ehk->blhk', x_ble, params['wk_ehk']) + params['bk_hk'][None, None, :, :]
        v_blhk = jnp.einsum('ble,ehk->blhk', x_ble, params['wv_ehk']) + params['bv_hk'][None, None, :, :]
        attn = jnp.einsum('blhk,bmhk->bhlm', q_blhk, k_blhk)
        b, l, h, k = q_blhk.shape
        attn = attn / jnp.sqrt(k)
        mask = jnp.triu(jnp.ones((l, l)), k=1).astype(x_ble.dtype)
        attn = jnp.where(mask[None, None, :, :], -jnp.inf, attn)
        attn = jax.nn.softmax(attn, axis=-1)
        values = jnp.einsum('blhk,bhlm->blhk', v_blhk, attn)
        out_ble = jnp.einsum('blhk,hke->ble', values, params['wo_hke']) + params['b_e']

        """
        q_blhk = jnp.einsum('ble,ehk->blhk', x_ble, params['wq_ehk']) + params['bq_hk'][None, None, :, :]
        k_blhk = jnp.einsum('ble,ehk->blhk', x_ble, params['wk_ehk']) + params['bk_hk'][None, None, :, :]
        v_blhk = jnp.einsum('ble,ehk->blhk', x_ble, params['wv_ehk']) + params['bv_hk'][None, None, :, :]

        if rope:
            q_blhk = apply_rope(q_blhk, q_blhk.shape[-1])
            k_blhk = apply_rope(k_blhk, k_blhk.shape[-1])

        attn_impl = "cudnn" if (q_blhk.dtype in (jnp.bfloat16, jnp.float16) and jax.default_backend() == "gpu") else None
        values_blhk = jax.nn.dot_product_attention(q_blhk, k_blhk, v_blhk, is_causal=True, implementation=attn_impl)
        out_ble = jnp.einsum('blhk,hke->ble', values_blhk, params['wo_hke']) + params['b_e']
        return out_ble

class Block:
    @staticmethod
    def init(key, h, e, layers, use_rmsnorm=False, use_swiglu=False):
        key, *subkeys = jax.random.split(key, 5)
        return {
            'ffn': Swiglu.init(subkeys[0], e, layers) if use_swiglu else FFN.init(subkeys[0], e, layers),
            'ln1': RMSNorm.init(subkeys[1], e) if use_rmsnorm else LayerNorm.init(subkeys[1], e),
            'attn': MHA.init(subkeys[2], h, e, layers),
            'ln2': RMSNorm.init(subkeys[3], e) if use_rmsnorm else LayerNorm.init(subkeys[3], e)
        }

    @staticmethod
    def apply(params, x_ble, use_rope=False):
        ln1_out = _apply_norm(params['ln1'], x_ble)
        attn_out = MHA.apply(params['attn'], ln1_out, use_rope)
        x_ble = x_ble + attn_out
        ln2_out = _apply_norm(params['ln2'], x_ble)
        ffn_out = Swiglu.apply(params['ffn'], ln2_out) if isinstance(params['ffn'], dict) and 'w1' in params['ffn'] else FFN.apply(params['ffn'], ln2_out)
        x_ble = x_ble + ffn_out
        return x_ble

class LayerNorm:
    eps = 1e-5

    @staticmethod
    def init(key, e):
        return {
            'gamma_e': jnp.ones(e),
            'beta_e': jnp.zeros(e),
        }

    @staticmethod
    def apply(params, x_ble):
        x_f32 = x_ble.astype(jnp.float32)
        mean_bl = jnp.mean(x_f32, axis=-1, keepdims=True)
        var_bl = jnp.var(x_f32, axis=-1, keepdims=True)
        norm_ble = ((x_f32 - mean_bl) * jax.lax.rsqrt(var_bl + LayerNorm.eps)).astype(x_ble.dtype)
        y_ble = params['gamma_e'] * norm_ble + params['beta_e']
        return y_ble

class RMSNorm:
    eps = 1e-5

    @staticmethod
    def init(key, e):
        return {
            'gamma_e': jnp.ones(e),
        }

    @staticmethod
    def apply(params, x_ble):
        x_f32 = x_ble.astype(jnp.float32)
        ms = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
        norm_ble = (x_f32 * jax.lax.rsqrt(ms + RMSNorm.eps)).astype(x_ble.dtype)
        y_ble = params['gamma_e'] * norm_ble
        return y_ble

class FFN:
    @staticmethod
    def init(key, e, layers):
        key, *subkeys = jax.random.split(key, 3)
        return {
            'fc': jax.random.normal(subkeys[0], (e, 4*e)) * 0.02,
            'proj': jax.random.normal(subkeys[1], (4*e, e)) * 0.02 / jnp.sqrt(2 * layers),
            'b1': jnp.zeros(4*e),
            'b2': jnp.zeros(e)
        }

    @staticmethod
    def apply(params, x_ble):
        x_blk = jnp.einsum('ble,ek->blk', x_ble, params['fc']) + params['b1']
        x_blk = jax.nn.gelu(x_blk)
        y_ble = jnp.einsum('blk,ke->ble', x_blk, params['proj']) + params['b2']
        return y_ble

class Swiglu:
    @staticmethod
    def init(key, e, layers):
        key, *subkeys = jax.random.split(key, 4)
        return {
            'w1': jax.random.normal(subkeys[0], (e, 4*e)) * 0.02,
            'w2': jax.random.normal(subkeys[1], (e, 4*e)) * 0.02,
            'w3': jax.random.normal(subkeys[2], (4*e, e)) * 0.02 / jnp.sqrt(2 * layers),
        }

    @staticmethod
    def apply(params, x_ble):
        x_blk1 = jax.nn.silu(jnp.einsum('ble,ek->blk', x_ble, params['w1']))
        x_blk2 = jnp.einsum('ble,ek->blk', x_ble, params['w2'])
        x_blk = x_blk1 * x_blk2
        return jnp.einsum('blk,ke->ble', x_blk, params['w3'])