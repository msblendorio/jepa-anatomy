"""H-JEPA in NumPy: three world models, one on top of the other.

    level 1   sees the picture, one prediction = 5 steps
    level 2   sees only the state of level 1, one prediction = 10 steps
    level 3   sees only the state of level 2, one prediction = 20 steps

The upper levels have no real actions: each uses 4 numbers, learned, that sum up a stretch of road.
Same computations as github.com/kevinghst/H-JEPA (MIT); test/test_reference.py compares the results.
"""
import numpy as np
from .lewm import LeWM, cem, distance, gelu, norm, silu, softmax

BUDGET, REPLAN = 210, 10  # steps for one goal and steps between two plans, as in the published evaluation
TOP_HORIZON = 6  # predictions of level 3 in the first plan: 120 steps


def renamed(weights, level):
    """The names of one level, turned into the ones LeWM uses."""
    table = (("action_encoder.", "pool."), ("action_embed.", "action_encoder."), ("encoder.projector.", "projector."), ("encoder.encoder.layers.", "encoder.encoder.layer."), ("encoder.encoder.embeddings.", "encoder.embeddings."),
             ("encoder.encoder.layernorm.", "encoder.layernorm."), ("predictor.predictor.", "predictor."), ("predictor.projector.", "pred_proj."),
             ("attention.o_proj", "attention.output.dense"), ("attention.q_proj", "attention.attention.query"),
             ("attention.k_proj", "attention.attention.key"), ("attention.v_proj", "attention.attention.value"), (".mlp.fc1", ".intermediate.dense"), (".mlp.fc2", ".output.dense"))
    out = {}
    for k, v in weights.items():
        if k.startswith(f"jepas.{level - 1}.") and not k.endswith("mask_token"):  # used only in training
            k = k.split(".", 2)[2]
            for a, b in table:
                k = k.replace(a, b, 1)
            out[k] = v
    return out


class Upper(LeWM):
    """Level 2 or 3: same predictor, but a small encoder that starts from the state below."""
    pred_heads, action_size = 8, 4

    def __init__(self, weights):
        self.w = {k: v for k, v in weights.items() if v.dtype == np.float32}
        self.roads = self.w.pop("latent_action_queue")  # the last 4000 actions of this level seen in training
        self.prior = self.roads.mean(0), self.roads.std(0)
        self.bounds = np.quantile(self.roads, .02, 0).astype(np.float32), np.quantile(self.roads, .98, 0).astype(np.float32)
        self.n_params = sum(v.size for k, v in self.w.items() if "running_" not in k)
        self.history, self.dim = self.w["predictor.pos_embedding"].shape[1:]
        self.pred_layers = 1 + max(int(k.split(".")[3]) for k in self.w if k.startswith("predictor.transformer.layers."))

    def encode(self, z, trace=None):
        h = norm(z, 1e-5, self.w["encoder.encoder.input_norm.weight"], self.w["encoder.encoder.input_norm.bias"])
        return self.linear("encoder.encoder.fc2", gelu(self.linear("encoder.encoder.fc1", h)))

    def embed_action(self, a):
        return self.linear("action_encoder.embed.2", silu(self.linear("action_encoder.embed.0", a.astype(np.float32))))

    def sum_up(self, c):
        """Two embedded actions of the level below, c (B,2,192) -> the 4 numbers of one action of this level."""
        w = self.w
        x = np.concatenate([np.repeat(w["pool.pos"][None, :1], len(c), 0), self.linear("pool.step_mlp.fc1", c) + w["pool.pos"][1:1 + c.shape[1]]], 1)
        n = "pool.encoder.layers.0."
        h = norm(x, 1e-5, w[n + "norm1.weight"], w[n + "norm1.bias"])
        qkv = h @ w[n + "self_attn.in_proj_weight"].T + w[n + "self_attn.in_proj_bias"]
        q, k, v = (t.reshape(*t.shape[:2], 2, -1).transpose(0, 2, 1, 3) for t in np.split(qkv, 3, -1))
        a = softmax(q @ k.transpose(0, 1, 3, 2) * np.float32(q.shape[-1] ** -.5))
        x = x + self.linear(n + "self_attn.out_proj", (a @ v).transpose(0, 2, 1, 3).reshape(x.shape))
        h = norm(x, 1e-5, w[n + "norm2.weight"], w[n + "norm2.bias"])
        x = x + self.linear(n + "linear2", np.maximum(self.linear(n + "linear1", h), 0))
        h = norm(gelu(self.linear("pool.head.0", x[:, 0])), 1e-5, w["pool.head.2.weight"], w["pool.head.2.bias"])
        return norm(self.linear("pool.head.3", h), 1e-6, w["pool.final_ln.weight"], w["pool.final_ln.bias"])


class HJEPA(LeWM):
    """Used as it is, it is its first level; `levels` holds all three."""
    def __init__(self, weights):
        super().__init__(renamed(weights, 1), pred_heads=8)
        self.levels = [self] + [Upper(renamed(weights, n)) for n in (2, 3)]
        self.n_params = sum(m.n_params for m in self.levels)

    def lift(self, z, a, b):
        """The state of level a seen from level b."""
        for m in self.levels[a:b]:
            z = m.encode(z)
        return z


def open_model(weights):
    return HJEPA(weights) if any(k.startswith("jepas.") for k in weights) else LeWM(weights)


def schedule(calls, horizon):
    """The published rule: the horizon shrinks from `horizon` to 1 while the steps run out."""
    if horizon == 1 or calls == 1:
        return [horizon] * calls
    if calls < horizon:
        return [max(1, int(np.ceil(1 + (horizon - 1) * (calls - 1 - i) / (calls - 1)))) for i in range(calls)]
    each, extra = divmod(calls, horizon)
    return [h for i, h in enumerate(range(horizon, 0, -1)) for _ in range(each + (i >= horizon - extra))]


def horizons(budget=BUDGET, top=TOP_HORIZON):
    """For each plan, how many predictions each level makes: [(level 1, level 2, level 3), ...]"""
    calls = int(np.ceil(budget / REPLAN))
    plans = [schedule(calls, top)]
    for _ in range(2):  # the lower levels look two predictions ahead, until the level above gives up
        alone = plans[0].index(1) if 1 in plans[0] else calls
        plans.insert(0, [2] * alone + (schedule(calls - alone, 2) if alone < calls else []))
    return list(zip(*plans))


def plan(model, z, goal, ahead, rng, samples=300, rounds=(15, 8, 8)):
    """From the top down: each level imagines how to approach its goal, and its first prediction becomes the goal
    of the level below. z, goal (192,): level 1 states. Yields, for each level, a dict with what it chose.
    A level with a single prediction left has nothing to split: it only lends its way of measuring.
    The authors improve the plans with gradients; here the search draws and selects, as in LeWM."""
    target, at, waypoint = model.lift(goal[None], 1, 3)[0], 3, False
    for n in (3, 2, 1):
        if n > 1 and ahead[n - 1] == 1:
            continue
        m, start = model.levels[n - 1], model.lift(z[None], 1, n)
        dream = lambda a: m.rollout(np.repeat(start[None], len(a), 0), a, history=1)

        def cost(a):
            seen = dream(a)
            if waypoint:  # compared where the level above will look: after two predictions
                return distance(model.lift(seen[:, 2], n, at), target)
            last = seen[:, -2:] if n == 1 and a.shape[1] > 1 else seen[:, -1:]
            return distance(model.lift(last, n, at), target).sum(1)
        how = {} if n == 1 else {"prior": m.prior, "bounds": m.bounds}
        for plans, costs, mean in cem(cost, ahead[n - 1], m.action_size, rng, samples, max(2, samples // 10), rounds[3 - n], **how):
            pass
        best = dream(mean[None])[0]
        yield {"level": n, "actions": mean, "states": best, "others": dream(plans[1::max(1, samples // 12)]), "cost": float(costs[0])}
        target, at, waypoint = best[1], n, True
