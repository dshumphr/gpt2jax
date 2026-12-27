import argparse
import functools
import os
import pickle
import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import tiktoken

from hellaswag import prepare_hellaswag_batches
from model import Transformer

#jax.config.update("jax_debug_nans", True)
def check_nan(tensor, name):
    if jnp.isnan(tensor).any():
        print(f"NaN detected in {name}")
        print(tensor)

use_rope = True
DEFAULT_COMPUTE_DTYPE = jnp.bfloat16 if jax.default_backend() == "gpu" else jnp.float32

def _cast_params(params, dtype):
    if dtype == jnp.float32:
        return params
    return jax.tree.map(lambda a: a.astype(dtype) if jnp.issubdtype(a.dtype, jnp.floating) else a, params)

def _loss_from_cast_params(model_params, x, y, use_rope=True, apply_fn=None):
    logits = (apply_fn or Transformer.apply)(model_params, x, use_rope)
    loss = optax.softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), y)
    return jnp.mean(loss)

@functools.partial(jax.jit, static_argnames=("use_rope", "compute_dtype", "apply_fn"))
def compute_loss(params, x, y, use_rope=use_rope, compute_dtype=DEFAULT_COMPUTE_DTYPE, apply_fn=None):
    model_params = _cast_params(params, compute_dtype)
    return _loss_from_cast_params(model_params, x, y, use_rope=use_rope, apply_fn=apply_fn)

@functools.partial(jax.jit, static_argnames=("use_rope", "compute_dtype", "apply_fn"))
def compute_loss_and_grads(params, x, y, use_rope=use_rope, compute_dtype=DEFAULT_COMPUTE_DTYPE, apply_fn=None):
    def loss_fn(p):
        return _loss_from_cast_params(_cast_params(p, compute_dtype), x, y, use_rope=use_rope, apply_fn=apply_fn)
    return jax.value_and_grad(loss_fn)(params)

def make_train_step(optimizer, use_rope=True, compute_dtype=DEFAULT_COMPUTE_DTYPE, apply_fn=None):
    def micro_loss(model_params, x, y):
        return _loss_from_cast_params(model_params, x, y, use_rope=use_rope, apply_fn=apply_fn)

    value_and_grad = jax.value_and_grad(micro_loss)

    @functools.partial(jax.jit, donate_argnums=(0, 1))
    def train_step(params, optimizer_state, x_mb, y_mb):
        model_params = _cast_params(params, compute_dtype)

        def accum_body(carry, batch):
            acc_grads, acc_loss = carry
            x_b, y_b = batch
            loss, grads = value_and_grad(model_params, x_b, y_b)
            acc_grads = jax.tree.map(lambda a, g: a + g.astype(jnp.float32), acc_grads, grads)
            return (acc_grads, acc_loss + loss), None

        init_grads = jax.tree.map(jnp.zeros_like, params)
        (sum_grads, sum_loss), _ = jax.lax.scan(
            accum_body, (init_grads, jnp.array(0.0, dtype=jnp.float32)), (x_mb, y_mb)
        )
        k = x_mb.shape[0]
        mean_grads = jax.tree.map(lambda g: g / k, sum_grads)
        mean_loss = sum_loss / k
        updates, optimizer_state = optimizer.update(mean_grads, optimizer_state, params)
        params = optax.apply_updates(params, updates)
        return params, optimizer_state, mean_loss

    return train_step

@functools.partial(jax.jit, static_argnames=("use_rope", "compute_dtype", "apply_fn"))
def compute_macro_loss(params, x_mb, y_mb, use_rope=True, compute_dtype=DEFAULT_COMPUTE_DTYPE, apply_fn=None):
    model_params = _cast_params(params, compute_dtype)

    def body(acc_loss, batch):
        x_b, y_b = batch
        return acc_loss + _loss_from_cast_params(model_params, x_b, y_b, use_rope=use_rope, apply_fn=apply_fn), None

    sum_loss, _ = jax.lax.scan(body, jnp.array(0.0, dtype=jnp.float32), (x_mb, y_mb))
    return sum_loss / x_mb.shape[0]

def custom_choice(key, a, p):
    """Custom implementation of random choice"""
    cum_probs = jnp.cumsum(p)
    r = jax.random.uniform(key)
    return jnp.argmin(cum_probs < r)

def sample(params, length):
    enc = tiktoken.get_encoding("gpt2")
    x = jnp.array([enc.encode("All:")])
    for i in range(length):
        logits = Transformer.apply(params, x, use_rope)
        probs = jax.nn.softmax(logits[:, -1, :], axis=-1)
        topk = jnp.argsort(probs[0])[-10:]
        topk_probs = probs[0][topk]
        topk_probs = topk_probs / jnp.sum(topk_probs)  # Renormalize
        if jnp.isnan(topk_probs).any():
            print("NaN detected in probs!")
            break
        tok = custom_choice(jax.random.PRNGKey(i), a=10, p=topk_probs)
        tok = topk[tok]
        x = jnp.concatenate([x, jnp.array([[tok]])], axis=1)
    return enc.decode(x[0].tolist())

def load_tokens(filename):
    return np.load(filename, mmap_mode='r')

class DataLoaderLite:
    def __init__(self, B, T, split, data_root="edu_fineweb10B"):
        self.B = B
        self.T = T
        assert split in {'train', 'val'}

        shards = os.listdir(data_root)
        shards = [s for s in shards if split in s]
        shards = sorted(shards)
        shards = [os.path.join(data_root, s) for s in shards]
        self.shards = shards
        assert len(shards) > 0, f"no shards found for split {split}"
        self.reset()

    def reset(self):
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard])
        self.current_position = 0

    def next_batch(self):
        B, T = self.B, self.T
        buf = np.asarray(self.tokens[self.current_position : self.current_position + B * T + 1], dtype=np.int32)
        x = buf[:-1].reshape(B, T)
        y = buf[1:].reshape(B, T)
        self.current_position += B * T
        if self.current_position + (B * T + 1) > len(self.tokens):
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_tokens(self.shards[self.current_shard])
            self.current_position = 0
        return x, y

    def next_macro_batch(self, accumulation_steps):
        xs = np.empty((accumulation_steps, self.B, self.T), dtype=np.int32)
        ys = np.empty((accumulation_steps, self.B, self.T), dtype=np.int32)
        for i in range(accumulation_steps):
            xs[i], ys[i] = self.next_batch()
        return xs, ys

def visualize_loss(loss_file_path):
    train_steps = []
    train_losses = []
    val_steps = []
    val_losses = []
    hellaswag_steps = []
    hellaswag_accuracies = []

    with open(loss_file_path, 'r') as f:
        for line in f:
            if 'Train Loss' in line:
                parts = line.split(',')
                step = int(parts[0].split()[1])
                loss = float(parts[1].split(':')[1])
                train_steps.append(step)
                train_losses.append(loss)
            elif 'Validation Loss' in line:
                parts = line.split(',')
                step = int(parts[0].split()[1])
                loss = float(parts[1].split(':')[1])
                val_steps.append(step)
                val_losses.append(loss)
            elif 'Hellaswag Accuracy' in line:
                parts = line.split(',')
                step = int(parts[0].split()[1])
                accuracy = float(parts[1].split(':')[1])
                hellaswag_steps.append(step)
                hellaswag_accuracies.append(accuracy)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12))
    
    ax1.semilogy(train_steps, train_losses, label='Train Loss')
    ax1.semilogy(val_steps, val_losses, label='Validation Loss')
    ax1.set_xlabel('Steps')
    ax1.set_ylabel('Loss (log scale)')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(hellaswag_steps, hellaswag_accuracies, label='Hellaswag Accuracy')
    ax2.set_xlabel('Steps')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Hellaswag Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('training_metrics.png')
    plt.close()

# Helper function for hellaswag evaluation (batched + length-bucketed)
@functools.partial(jax.jit, static_argnames=("use_rope", "compute_dtype", "apply_fn"))
def hellaswag_batch_preds(params, tokens_b4l, mask_b4l, use_rope=True, compute_dtype=DEFAULT_COMPUTE_DTYPE, apply_fn=None):
    b, c, l = tokens_b4l.shape
    model_params = _cast_params(params, compute_dtype)
    flat_tokens = tokens_b4l.reshape(b * c, l)
    logits = (apply_fn or Transformer.apply)(model_params, flat_tokens, use_rope).astype(jnp.float32)
    shift_logits = logits[:, :-1, :]
    shift_tokens = flat_tokens[:, 1:]
    shift_losses = optax.softmax_cross_entropy_with_integer_labels(shift_logits, shift_tokens)
    shift_mask = mask_b4l.reshape(b * c, l)[:, 1:]
    sum_loss = jnp.sum(shift_losses * shift_mask, axis=-1)
    denom = jnp.maximum(jnp.sum(shift_mask, axis=-1), 1)
    avg_loss = (sum_loss / denom).reshape(b, c)
    return jnp.argmin(avg_loss, axis=-1)

# Hellaswag evaluation function
def evaluate_hellaswag(params, use_rope=True, compute_dtype=DEFAULT_COMPUTE_DTYPE, batch_size=32, split="val", apply_fn=None):
    batches = prepare_hellaswag_batches(split=split, batch_size=batch_size)
    pending = []
    for tokens, mask, labels, valid_count in batches:
        preds = hellaswag_batch_preds(
            params, tokens, mask, use_rope=use_rope, compute_dtype=compute_dtype, apply_fn=apply_fn
        )
        pending.append((preds, labels, valid_count))

    num_correct_norm = 0
    num_total = 0
    for preds, labels, valid_count in pending:
        preds_np = np.asarray(preds)
        num_correct_norm += int(np.sum(preds_np[:valid_count] == labels[:valid_count]))
        num_total += valid_count
    return num_correct_norm / num_total

def parse_args():
    parser = argparse.ArgumentParser(description="Train GPT-2 in JAX with BF16 mixed precision")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--total-tokens", type=int, default=524288)
    parser.add_argument("--max-steps", type=int, default=19073)
    parser.add_argument("--warmup-steps", type=int, default=715)
    parser.add_argument("--eval-interval", type=int, default=1000)
    parser.add_argument("--hellaswag-batch-size", type=int, default=32)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16" if jax.default_backend() == "gpu" else "float32")
    parser.add_argument("--data-dir", type=str, default="edu_fineweb10B")
    return parser.parse_args()

def main():
    args = parse_args()
    compute_dtype = jnp.bfloat16 if args.dtype == "bfloat16" else jnp.float32

    # Hparams
    heads = 12
    layers = 12
    hidden_size = 768
    vocab_size = 50304
    B = args.batch_size
    L = args.seq_len
    max_steps = args.max_steps

    assert args.total_tokens % (B * L) == 0, "total_tokens must be divisible by B * L"
    tokens_per_batch = B * L
    accumulation_steps = args.total_tokens // tokens_per_batch

    # Initialize FP32 master parameters
    key = jax.random.PRNGKey(0)
    params = Transformer.init(key, vocab_size, heads, hidden_size, layers, L, True, True)

    # Learning rate scheduler using optax
    max_lr = 6e-4
    min_lr = max_lr * 0.1
    if max_steps <= 1:
        schedule_fn = optax.constant_schedule(max_lr)
    else:
        warmup_steps = min(args.warmup_steps, max_steps - 1)
        init_lr = max_lr / max(warmup_steps, 1)
        schedule_fn = optax.warmup_cosine_decay_schedule(
            init_value=init_lr,
            peak_value=max_lr,
            warmup_steps=warmup_steps,
            decay_steps=max_steps,
            end_value=min_lr
        )

    # Initialize FP32 optimizer (applied once per macro-step inside train_step)
    weight_decay = 0.1
    mask = jax.tree.map(lambda x: x.ndim >= 2, params)
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=schedule_fn, b1=0.9, b2=0.95, weight_decay=weight_decay, mask=mask)
    )
    optimizer_state = optimizer.init(params)
    train_step = make_train_step(optimizer, use_rope=use_rope, compute_dtype=compute_dtype)

    dataloader = DataLoaderLite(B, L, 'train', data_root=args.data_dir)
    valloader = DataLoaderLite(B, L, 'val', data_root=args.data_dir)
    start_time = time.time()

    with open("loss_history.txt", "w") as loss_file:
        for step in range(max_steps):
            x_mb, y_mb = dataloader.next_macro_batch(accumulation_steps)
            params, optimizer_state, train_loss = train_step(params, optimizer_state, x_mb, y_mb)
            train_loss_val = float(train_loss)

            tokens_processed = (step + 1) * tokens_per_batch * accumulation_steps
            elapsed_time = time.time() - start_time
            tokens_per_second = tokens_processed / elapsed_time

            print(f"Step {step + 1}, Train Loss: {train_loss_val:.4f}, Tokens/s: {tokens_per_second:.2f}")
            loss_file.write(f"Step {step + 1}, Train Loss: {train_loss_val:.4f}, Tokens/s: {tokens_per_second:.2f}\n")

            if (step + 1) % args.eval_interval == 0 or (step + 1) == max_steps:
                valloader.reset()
                vx_mb, vy_mb = valloader.next_macro_batch(accumulation_steps)
                val_loss = float(compute_macro_loss(params, vx_mb, vy_mb, use_rope=use_rope, compute_dtype=compute_dtype))
                print(f"Step {step + 1}, Validation Loss: {val_loss:.4f}")
                loss_file.write(f"Step {step + 1}, Validation Loss: {val_loss:.4f}\n")

                hellaswag_accuracy = evaluate_hellaswag(
                    params,
                    use_rope=use_rope,
                    compute_dtype=compute_dtype,
                    batch_size=args.hellaswag_batch_size,
                )
                print(f"Step {step + 1}, Hellaswag Accuracy: {hellaswag_accuracy:.4f}")
                loss_file.write(f"Step {step + 1}, Hellaswag Accuracy: {hellaswag_accuracy:.4f}\n")

                loss_file.flush()

    print("\nTraining completed. Final sample output:")
    print(sample(params, 10))

    # Save final model
    final_checkpoint = {
        'params': params,
        'optimizer_state': optimizer_state
    }
    with open('final_model.pkl', 'wb') as f:
        pickle.dump(final_checkpoint, f)
    print("Final model saved.")

    # Visualize loss results
    visualize_loss("loss_history.txt")
    print("Training metrics plot saved as 'training_metrics.png'")

if __name__ == "__main__":
    main()