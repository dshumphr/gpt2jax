"""Four-arm 1B-token pilot for gpt2jax + post-hoc probes.

Arms:
  A: control  - Transformer (RMSNorm + SwiGLU), AdamW, BF16 + cuDNN FA
  B: A + Muon - NS5-orthogonalized momentum on 2-D block matrices
  C: A + S^2-LLG trunk - unit-norm 3-vector states, Mobius/Gilbert updates
  D: A + Loxo-Rel - log-time loxodromic relative attention per head

Post-hoc probes on the trained checkpoints:
  - per-tensor symmetric INT8 / INT4 fake-quant val PPL
  - length extrapolation: val loss at L = 2048 / 4096 (trained at 1024)
  - synthetic passkey retrieval at L = 512 / 1024 / 2048 / 4096

Usage:
  python run_pilot.py --arms A,B,C,D [--train-tokens 1e9] [--eval-interval 250]
                      [--no-train] [--no-post] [--data-dir edu_fineweb10B]
"""

import argparse
import json
import math
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tiktoken

import pilot_arms
import train_gpt2
from model import Transformer
from train_gpt2 import DataLoaderLite

VOCAB = 50304
HEADS = 12
LAYERS = 12
HIDDEN = 768
SEQ = 1024
MACRO_TOKENS = 524288  # B(16) * L(1024) * K(32)

ENC = tiktoken.get_encoding("gpt2")


def build_arm(name, compute_dtype, max_steps, muon_scale=1.0):
    """Return (params, optimizer_state, train_step, apply_fn) for an arm."""
    params = Transformer.init(
        jax.random.PRNGKey(0), VOCAB, HEADS, HIDDEN, LAYERS, SEQ, True, True
    )
    apply_fn, use_muon = Transformer.apply, False
    if name == "B":
        use_muon = True
    elif name == "C":
        pilot_arms.init_s2_params(params)
        apply_fn = pilot_arms.s2_apply
    elif name == "D":
        for blk in params["blocks"]:
            blk["attn"]["alpha_h"] = pilot_arms.loxo_alpha_init(HEADS)
        apply_fn = pilot_arms.loxo_apply
    elif name != "A":
        raise ValueError(f"unknown arm {name!r}")

    warmup = max(1, int(0.0375 * max_steps))
    max_lr = 6e-4
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=max_lr / warmup, peak_value=max_lr,
        warmup_steps=warmup, decay_steps=max_steps, end_value=max_lr * 0.1,
    )
    if use_muon:
        optimizer = pilot_arms.MuonAdamW(schedule, muon_scale=muon_scale)
    else:
        mask = jax.tree.map(lambda x: x.ndim >= 2, params)
        optimizer = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.adamw(learning_rate=schedule, b1=0.9, b2=0.95,
                        weight_decay=0.1, mask=mask),
        )
    opt_state = optimizer.init(params)
    train_step = train_gpt2.make_train_step(
        optimizer, use_rope=True, compute_dtype=compute_dtype, apply_fn=apply_fn
    )
    return params, opt_state, train_step, apply_fn


def eval_val_loss(params, apply_fn, compute_dtype, valloader, k=32):
    valloader.reset()
    vx, vy = valloader.next_macro_batch(k)
    return float(train_gpt2.compute_macro_loss(
        params, vx, vy, use_rope=True, compute_dtype=compute_dtype, apply_fn=apply_fn
    ))


def eval_hellaswag(params, apply_fn, compute_dtype, batch_size=32):
    from hellaswag import prepare_hellaswag_batches
    batches = prepare_hellaswag_batches("val", batch_size=batch_size)
    correct = total = 0
    for tokens, mask, labels, valid in batches:
        preds = np.asarray(train_gpt2.hellaswag_batch_preds(
            params, tokens, mask, use_rope=True, compute_dtype=compute_dtype,
            apply_fn=apply_fn,
        ))
        correct += int(np.sum(preds[:valid] == labels[:valid]))
        total += valid
    return correct / total


def train_arm(name, args, compute_dtype, max_steps, summary):
    params, opt_state, train_step, apply_fn = build_arm(
        name, compute_dtype, max_steps, muon_scale=args.muon_scale
    )
    dataloader = DataLoaderLite(16, SEQ, "train", data_root=args.data_dir)
    valloader = DataLoaderLite(16, SEQ, "val", data_root=args.data_dir)

    log_path = f"pilot_{name}{args.tag}.jsonl"
    arm_rec = {"arm": name, "steps": max_steps, "tokens": max_steps * MACRO_TOKENS,
               "evals": []}
    t_start = time.time()
    compile_s = None
    step_times = []
    with open(log_path, "w") as f:
        for step in range(max_steps):
            x_mb, y_mb = dataloader.next_macro_batch(32)
            t0 = time.time()
            params, opt_state, loss = train_step(params, opt_state, x_mb, y_mb)
            loss_v = float(loss)
            step_times.append(time.time() - t0)
            if step == 0:
                compile_s = step_times[0]
            if (step + 1) % args.eval_interval == 0 or (step + 1) == max_steps:
                vl = eval_val_loss(params, apply_fn, compute_dtype, valloader)
                hs = eval_hellaswag(params, apply_fn, compute_dtype)
                rec = {"step": step + 1, "train_loss": loss_v, "val_loss": vl,
                       "hellaswag": hs, "elapsed_s": round(time.time() - t_start, 1)}
                arm_rec["evals"].append(rec)
                line = (f"Arm {name} step {step+1}/{max_steps} train={loss_v:.4f} "
                        f"val={vl:.4f} hellaswag={hs:.4f} "
                        f"({(step+1)*MACRO_TOKENS/(time.time()-t_start):,.0f} tok/s)")
                print(line, flush=True)
                f.write(json.dumps(rec) + "\n")
                f.flush()
            elif (step + 1) % 50 == 0:
                steady = step_times[1:] if len(step_times) > 1 else step_times
                print(f"Arm {name} step {step+1}/{max_steps} train={loss_v:.4f} "
                      f"({(step+1)*MACRO_TOKENS/(time.time()-t_start):,.0f} tok/s)",
                      flush=True)

    steady = step_times[1:] if compile_s is not None else step_times
    arm_rec["mean_step_s"] = round(float(np.mean(steady)), 4)
    arm_rec["tokens_per_s"] = round(MACRO_TOKENS / float(np.mean(steady)))
    arm_rec["total_s"] = round(time.time() - t_start, 1)
    summary[name + args.tag] = arm_rec
    with open(f"pilot_{name}{args.tag}_params.pkl", "wb") as f:
        pickle.dump(params, f)
    print(f"Arm {name} done in {arm_rec['total_s']/3600:.2f} h "
          f"({arm_rec['tokens_per_s']:,} tok/s steady); checkpoint saved.", flush=True)
    return params, apply_fn


# ---------------------------------------------------------------------------
# Post-hoc probes


def fake_quantize(params, bits):
    qmax = float(2 ** (bits - 1) - 1)

    def q(leaf):
        if not jnp.issubdtype(leaf.dtype, jnp.floating):
            return leaf
        amax = jnp.max(jnp.abs(leaf))
        scale = jnp.maximum(amax, 1e-8) / qmax
        return jnp.round(jnp.clip(leaf / scale, -qmax, qmax)) * scale

    return jax.tree.map(q, params)


def probe_quant(params, apply_fn, compute_dtype, valloader):
    out = {}
    for bits in (8, 4):
        qparams = fake_quantize(params, bits)
        out[f"val_ppl_int{bits}"] = round(math.exp(
            eval_val_loss(qparams, apply_fn, compute_dtype, valloader)
        ), 4)
    return out


def probe_length_extrap(params, apply_fn, compute_dtype, valloader):
    out = {}
    tokens = np.asarray(valloader.tokens[: 8 * 4097], dtype=np.int32)
    for t_len in (2048, 4096):
        buf = tokens.reshape(-1)
        need = 8 * (t_len + 1)
        buf = buf[:need].reshape(1, 8, t_len + 1)
        x, y = buf[:, :, :-1], buf[:, :, 1:]
        model_params = train_gpt2._cast_params(params, compute_dtype)
        lp = (apply_fn or Transformer.apply)(model_params, x.reshape(-1, t_len), True)
        loss = optax.softmax_cross_entropy_with_integer_labels(
            lp.astype(jnp.float32), y.reshape(-1, t_len)
        )
        out[f"val_loss_L{t_len}"] = round(float(jnp.mean(loss)), 4)
    return out


def make_passkey_seq(length, needle, key_pos_frac=0.33):
    """needle inserted at ~key_pos_frac of the sequence; query prompt appended."""
    total = max(length - len(needle) - 4, 8)
    pos = int(total * key_pos_frac)
    filler = np.random.default_rng(1234).integers(0, VOCAB, size=total)
    seq = np.concatenate([filler[:pos], needle, filler[pos:]]).astype(np.int32)
    return seq


def probe_passkey(params, apply_fn, compute_dtype, lengths=(512, 1024, 2048, 4096),
                  keys=("17", "42", "68", "93")):
    needle_all = ENC.encode(" The secret number is {}.".format(keys[0]))
    out = {}
    for t_len in lengths:
        correct = 0
        n = 0
        for ki in range(len(keys)):
            key = keys[ki]
            needle = needle_all if ki == 0 else ENC.encode(" The secret number is {}.".format(key))
            seq = make_passkey_seq(min(t_len, 4096), needle)
            query = ENC.encode(" The secret number is")
            ctx = np.concatenate([seq, query]).astype(np.int32)
            if len(ctx) > t_len:
                ctx = ctx[-t_len:]
            x = ctx[None, :]
            for _ in range(len(key) + 1):
                logits = (apply_fn or Transformer.apply)(
                    train_gpt2._cast_params(params, compute_dtype), x, True
                )
                nxt = jnp.argmax(logits[0, -1, :])
                x = jnp.concatenate([x, jnp.reshape(nxt, (1, 1))], axis=1)
                if x.shape[1] - len(ctx) >= len(key):
                    break
            gen = ENC.decode(x[0, len(ctx):].tolist()).strip().rstrip(".")
            correct += int(gen == key)
            n += 1
        out[f"passkey_L{t_len}"] = f"{correct}/{n}"
    return out


def main():
    parser = argparse.ArgumentParser(description="4-arm 1B-token gpt2jax pilot")
    parser.add_argument("--arms", type=str, default="A,B,C,D")
    parser.add_argument("--train-tokens", type=int, default=1_000_000_000)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--data-dir", type=str, default="edu_fineweb10B")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--no-train", action="store_true")
    parser.add_argument("--no-post", action="store_true")
    parser.add_argument("--summary", type=str, default="pilot_summary.json")
    parser.add_argument("--muon-scale", type=float, default=1.0)
    parser.add_argument("--tag", type=str, default="", help="suffix for pilot_<arm><tag>.jsonl outputs")
    args = parser.parse_args()

    compute_dtype = jnp.bfloat16 if args.dtype == "bfloat16" else jnp.float32
    max_steps = max(1, args.train_tokens // MACRO_TOKENS)
    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    summary = {}
    if os.path.exists(args.summary):
        with open(args.summary) as f:
            summary = json.load(f)

    for name in arms:
        if not args.no_train:
            params, apply_fn = train_arm(name, args, compute_dtype, max_steps, summary)
            with open(args.summary, "w") as f:
                json.dump(summary, f, indent=2)
        else:
            pkl = f"pilot_{name}{args.tag}_params.pkl"
            if not os.path.exists(pkl):
                print(f"Arm {name}: no checkpoint {pkl}, skipping post probes", flush=True)
                continue
            with open(pkl, "rb") as f:
                params = pickle.load(f)
            apply_fn = (pilot_arms.s2_apply if name == "C"
                        else pilot_arms.loxo_apply if name == "D"
                        else Transformer.apply)

        if args.no_post:
            continue
        print(f"Arm {name}: post probes...", flush=True)
        valloader = DataLoaderLite(16, SEQ, "val", data_root=args.data_dir)
        post = {}
        post.update(probe_quant(params, apply_fn, compute_dtype, valloader))
        post.update(probe_length_extrap(params, apply_fn, compute_dtype, valloader))
        post.update(probe_passkey(params, apply_fn, compute_dtype))
        summary.setdefault(name + args.tag, {"arm": name})["post"] = post
        print(f"Arm {name} post: {json.dumps(post)}", flush=True)
        with open(args.summary, "w") as f:
            json.dump(summary, f, indent=2)

    with open(args.summary, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== Pilot summary ===", flush=True)
    for name in arms:
        rec = summary.get(name + args.tag, {})
        evals = rec.get("evals", [])
        last = evals[-1] if evals else {}
        print(f"Arm {name}: val={last.get('val_loss')} hellaswag={last.get('hellaswag')} "
              f"tok/s={rec.get('tokens_per_s')} post={rec.get('post')}", flush=True)


if __name__ == "__main__":
    main()
