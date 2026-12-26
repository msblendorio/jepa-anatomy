"""LeWorldModel in NumPy, readable from top to bottom.

    frame --encode--> z          a picture becomes 192 numbers
    z + action --predict--> z'   the next 192 numbers, without ever drawing the next picture

Same names and same computations as the original PyTorch code (github.com/lucas-maes/le-wm, MIT);
test/test_reference.py compares the results.
"""
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np

POOL = ThreadPoolExecutor(min(8, os.cpu_count() or 1))  # NumPy uses one core for everything but matrix products

MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet statistics, as in training
STD = np.array([0.229, 0.224, 0.225], np.float32)


def gelu(x):
    """x * Phi(x), with erf from Abramowitz and Stegun 7.1.26 (error below 2e-7)."""
    a = np.abs(x) * np.float32(2 ** -.5)
    t = 1 / (1 + np.float32(.3275911) * a)
    p = t * (.254829592 + t * (-.284496736 + t * (1.421413741 + t * (-1.453152027 + t * np.float32(1.061405429)))))
    tail = .5 * p * np.exp(-a * a)  # 1 - Phi(|x|)
    return x * np.where(x < 0, tail, 1 - tail)


def silu(x):
    return x / (1 + np.exp(-np.clip(x, -60, 60)))


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def norm(x, eps, w=None, b=None):
    x = x - x.mean(-1, keepdims=True)
    x = x / np.sqrt((x * x).mean(-1, keepdims=True) + np.float32(eps))
    return x if w is None else x * w + b


def heads(x, n):
    return x.reshape(*x.shape[:2], n, -1).transpose(0, 2, 1, 3)


class LeWM:
    def __init__(self, weights, pred_heads=16):
        self.w = {k: v for k, v in weights.items() if v.dtype == np.float32}
        self.n_params = sum(v.size for k, v in self.w.items() if "running_" not in k)
        self.dim = self.w["encoder.embeddings.cls_token"].shape[-1]
        self.patch = self.w["encoder.embeddings.patch_embeddings.projection.weight"].shape[-1]
        self.enc_layers = 1 + max(int(k.split(".")[3]) for k in self.w if k.startswith("encoder.encoder.layer."))
        self.pred_layers = 1 + max(int(k.split(".")[3]) for k in self.w if k.startswith("predictor.transformer.layers."))
        self.enc_heads, self.pred_heads = 3, pred_heads  # not written in the tensors: from the published config.json
        self.history = self.w["predictor.pos_embedding"].shape[1]
        self.action_size = self.w["action_encoder.patch_embed.weight"].shape[1]

    def linear(self, name, x):
        # one flat matrix product: on 3-D arrays NumPy does one small product per sample, 16 times slower
        y = (x.reshape(-1, x.shape[-1]) @ self.w[name + ".weight"].T).reshape(*x.shape[:-1], len(self.w[name + ".weight"]))
        return y + self.w[name + ".bias"] if name + ".bias" in self.w else y

    def mlp_bn(self, name, x, training=False):
        """Projector: linear, BatchNorm, GELU, linear. BatchNorm uses the statistics saved in training or,
        as it does during training, those of the batch x itself."""
        h = self.linear(f"{name}.net.0", x)
        bn = f"{name}.net.1."
        mean, var = (h.mean(0), h.var(0)) if training else (self.w[bn + "running_mean"], self.w[bn + "running_var"])
        h = (h - mean) / np.sqrt(var + np.float32(1e-5))
        return self.linear(f"{name}.net.3", gelu(h * self.w[bn + "weight"] + self.w[bn + "bias"]))

    # ---- encoder: a Vision Transformer (ViT-Tiny) ----

    def encode(self, frames, trace=None, project=True):
        """frames (B,224,224,3) uint8 -> z (B,192). trace: list that receives the attention of each layer.
        project=False stops before the projector."""
        if len(frames) > 16:  # small batches: less memory, same speed
            return np.concatenate(list(POOL.map(lambda i: self.encode(frames[i:i + 16], project=project), range(0, len(frames), 16))))
        w, p = self.w, self.patch
        x = (frames.astype(np.float32) / 255 - MEAN) / STD
        B, side = len(x), x.shape[1] // p
        x = x.reshape(B, side, p, side, p, 3).transpose(0, 1, 3, 5, 2, 4).reshape(B, side * side, -1)
        e = "encoder.embeddings."
        x = x @ w[e + "patch_embeddings.projection.weight"].reshape(self.dim, -1).T + w[e + "patch_embeddings.projection.bias"]
        x = np.concatenate([np.repeat(w[e + "cls_token"], B, 0), x], 1) + w[e + "position_embeddings"]
        for i in range(self.enc_layers):
            n = f"encoder.encoder.layer.{i}."
            h = norm(x, 1e-12, w[n + "layernorm_before.weight"], w[n + "layernorm_before.bias"])
            q, k, v = (heads(self.linear(n + "attention.attention." + s, h), self.enc_heads) for s in ("query", "key", "value"))
            a = softmax(q @ k.transpose(0, 1, 3, 2) * np.float32(q.shape[-1] ** -.5))
            if trace is not None:
                trace.append(a[:, :, 0, 1:])  # where the summary token looks: (B, heads, patches)
            x = x + self.linear(n + "attention.output.dense", (a @ v).transpose(0, 2, 1, 3).reshape(x.shape))
            h = norm(x, 1e-12, w[n + "layernorm_after.weight"], w[n + "layernorm_after.bias"])
            x = x + self.linear(n + "output.dense", gelu(self.linear(n + "intermediate.dense", h)))
        cls = norm(x[:, 0], 1e-12, w["encoder.layernorm.weight"], w["encoder.layernorm.bias"])
        return self.mlp_bn("projector", cls) if project else cls

    # ---- predictor: a small causal transformer, steered by the actions ----

    def embed_action(self, a):
        """a (B,T,10): five normalized moves -> (B,T,192)."""
        h = a.astype(np.float32) @ self.w["action_encoder.patch_embed.weight"][..., 0].T + self.w["action_encoder.patch_embed.bias"]
        return self.linear("action_encoder.embed.2", silu(self.linear("action_encoder.embed.0", h)))

    def predict(self, z, c, trace=None):
        """z (B,T,192) states, c (B,T,192) embedded actions -> the state after each one (B,T,192)."""
        w, T = self.w, z.shape[1]
        x = z + w["predictor.pos_embedding"][:, :T]
        future = np.triu(np.full((T, T), -np.inf, np.float32), 1)  # each step sees only itself and the past
        for i in range(self.pred_layers):
            n = f"predictor.transformer.layers.{i}."
            # AdaLN-zero: the action does not enter as a token, it sets shift, scale and gate of every layer
            s1, k1, g1, s2, k2, g2 = np.split(self.linear(n + "adaLN_modulation.1", silu(c)), 6, -1)
            h = norm(x, 1e-6) * (1 + k1) + s1
            h = norm(h, 1e-5, w[n + "attn.norm.weight"], w[n + "attn.norm.bias"])
            q, k, v = (heads(m, self.pred_heads) for m in np.split(self.linear(n + "attn.to_qkv", h), 3, -1))
            a = softmax(q @ k.transpose(0, 1, 3, 2) * np.float32(q.shape[-1] ** -.5) + future)
            att = g1 * self.linear(n + "attn.to_out.0", (a @ v).transpose(0, 2, 1, 3).reshape(*x.shape[:2], -1))
            x = x + att
            h = norm(x, 1e-6) * (1 + k2) + s2
            h = norm(h, 1e-5, w[n + "mlp.net.0.weight"], w[n + "mlp.net.0.bias"])
            mlp = g2 * self.linear(n + "mlp.net.4", gelu(self.linear(n + "mlp.net.1", h)))
            x = x + mlp
            if trace is not None:
                trace.append({"att": att, "mlp": mlp, "attention": a})
        x = norm(x, 1e-5, w["predictor.transformer.norm.weight"], w["predictor.transformer.norm.bias"])
        return self.mlp_bn("pred_proj", x)

    def rollout(self, z, actions, history=None):
        """Imagines the future: z (B,1,192) and actions (B,T,10) -> (B,T+1,192), feeding on its own predictions."""
        if len(z) > 50:  # many plans together: split among the cores
            return np.concatenate(list(POOL.map(lambda i: self.rollout(z[i:i + 50], actions[i:i + 50], history), range(0, len(z), 50))))
        c, H = self.embed_action(actions), history or self.history
        for t in range(actions.shape[1]):
            start = max(0, t + 1 - H)
            z = np.concatenate([z, self.predict(z[:, start:t + 1], c[:, start:t + 1])[:, -1:]], 1)
        return z


def distance(a, b):
    """Squared distance between states: the loss in training, the energy to minimize in planning."""
    return ((a - b) ** 2).sum(-1)


def epps_pulley(h):
    """SIGReg on each column of h (N, projections): 0 = a perfect standard bell curve. Same constants as in training."""
    t = np.linspace(0, 3, 17, dtype=np.float32)
    phi = np.exp(-t * t / 2)
    weights = np.full(17, 2 * 3 / 16, np.float32)
    weights[[0, -1]] = 3 / 16
    x = h[..., None] * t
    return (((np.cos(x).mean(0) - phi) ** 2 + np.sin(x).mean(0) ** 2) @ (weights * phi)) * len(h)


def sigreg(z, projections=1024, seed=0):
    A = np.random.default_rng(seed).standard_normal((z.shape[1], projections)).astype(np.float32)
    return float(epps_pulley(z @ (A / np.linalg.norm(A, axis=0))).mean())


def cem(cost, horizon, size, rng, samples=300, elites=30, rounds=30, prior=(0, 1), bounds=None):
    """Cross-entropy method: try many random plans, keep the best ones, draw new ones around them.
    Yields after each round (plans sorted by cost, costs, mean plan). prior: mean and spread of the first plans."""
    mean, std = (np.full((horizon, size), v, np.float32) for v in prior)
    for _ in range(rounds):
        plans = mean + std * rng.standard_normal((samples, horizon, size), dtype=np.float32)
        plans[0] = mean  # the current best guess always competes
        if bounds:
            plans = plans.clip(*bounds)
        c = cost(plans)
        order = np.argsort(c)
        best = plans[order[:elites]]
        mean, std = best.mean(0), best.std(0, ddof=1)
        yield plans[order], c[order], mean
