"""D-JEPA in NumPy: choosing among imagined futures (Liu et al., 2026, arXiv:2609.24749).

    63 action sequences --LeWorldModel--> 63 futures --distance from the goal--> a ranking
                        --TD-JEPA-------> 63 futures --distance from the goal--> another ranking
    both rankings + both futures --relational module--> a small correction --> the choice

The two world models have the shape of LeWorldModel (engine/lewm.py) and stay as they are. What D-JEPA adds is the module:
it looks at all the candidates together and learned, from actions really carried out, which differences matter.
Same names and same computations as github.com/NEBULIS-Lab/D-JEPA (Apache 2.0); test/test_reference.py compares the results.
"""
import math
import numpy as np
from .lewm import LeWM, gelu, heads, norm, softmax
from .worlds import BLOCK

COUNT, AHEAD, PAST = 63, 5, 2  # candidates, moves imagined, moves already made: the module only knows these sizes
MEAN, STD = np.array([-.007812565, .0068606865], np.float32), np.array([.20846748, .20674866], np.float32)  # config.json
ALPHA, GATE, LIMIT = .42, -.03162526342176623, .2  # weight of LeWorldModel's ranking, threshold, largest correction
FAMILIES = {"noisy_0.05": 32, "noisy_0.15": 32, "noisy_0.3": 32, "shuffled": 31, "smooth_random": 64, "uniform_random": 64}


def ranks(x):
    """0 = the best, 1 = the worst. Equal values: the first one wins."""
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r / (len(x) - 1)


class DJEPA:
    def __init__(self, weights):
        part = lambda name: {k[len(name) + 1:]: v for k, v in weights.items() if k.startswith(name + ".")}
        self.lewm, self.td = LeWM(part("lewm")), LeWM(part("tdjepa"))
        self.w = part("refiner")
        self.n_params = sum(v.size for v in self.w.values())

    def futures(self, model, frames, past, plans):
        """Three pictures, two moves already made (2,5,2) and N plans (N,25,2) -> the states of the 5 moves to come (N,5,192)."""
        a = np.concatenate([np.repeat(past.reshape(1, -1, 2), len(plans), 0), plans], 1).astype(np.float32)
        c = model.embed_action(((a - MEAN) / STD).reshape(len(plans), -1, BLOCK * 2))
        z = np.repeat(model.encode(frames)[None], len(plans), 0)
        for t in range(PAST, PAST + AHEAD):
            z = np.concatenate([z, model.predict(z[:, t - 2:t + 1], c[:, t - 2:t + 1])[:, -1:]], 1)
        return z[:, -AHEAD:]

    def correct(self, lewm, lewm_goal, td, td_goal, lewm_rank, td_rank):
        """The relational module: 63 candidates in, 63 corrections between -0.2 and 0.2 out. The order they arrive in does not matter."""
        w = self.w
        lin = lambda n, x: x @ w[n + ".weight"].T + (w[n + ".bias"] if n + ".bias" in w else 0)
        ln = lambda n, x: norm(x, 1e-5, w[n + ".weight"], w[n + ".bias"])
        x = np.concatenate([norm(lewm - lewm_goal, 1e-5), norm(td - td_goal, 1e-5), lewm_rank[:, None], td_rank[:, None]], 1).astype(np.float32)
        x = gelu(ln("candidate_encoder.1", lin("candidate_encoder.0", x)))[None]
        for i in range(2):
            n = f"set_encoder.layers.{i}."
            h = ln(n + "norm1", x)
            q, k, v = (heads(m, 4) for m in np.split(h @ w[n + "self_attn.in_proj_weight"].T + w[n + "self_attn.in_proj_bias"], 3, -1))
            a = softmax(q @ k.transpose(0, 1, 3, 2) * np.float32(q.shape[-1] ** -.5))
            x = x + lin(n + "self_attn.out_proj", (a @ v).transpose(0, 2, 1, 3).reshape(x.shape))
            x = x + lin(n + "linear2", gelu(lin(n + "linear1", ln(n + "norm2", x))))
        return LIMIT * np.tanh(lin("correction_up", np.tanh(lin("correction_down", x[0])))[:, 0])

    def choose(self, lewm, lewm_goal, td, td_goal, lewm_cost, td_cost):
        """The last imagined states of the 63 candidates (63,192), the goal and both distances from it -> who picks what."""
        a, b = ranks(lewm_cost), ranks(td_cost)
        base = ALPHA * a + (1 - ALPHA) * b
        fix = self.correct(lewm, lewm_goal, td, td_goal, a, b)
        score = base.astype(np.float32) + fix
        # the correction counts only if the winner stands out enough, otherwise the plain mix of the two rankings decides
        used = round(float(base.min()) - float(score.min()), 4) > GATE
        return {"lewm": int(a.argmin()), "td": int(b.argmin()), "base": int(base.argmin()), "djepa": int((score if used else base).argmin()),
                "ranks": (a, b), "mix": base, "correction": fix, "score": score if used else base, "used": used}

    def decide(self, frames, past, plans, goal):
        half = lambda x: x.astype(np.float16).astype(np.float32)  # the module was trained on states saved with half the digits
        ends, costs = [], []
        for m in (self.lewm, self.td):
            z, g = self.futures(m, frames, past, plans)[:, -1], m.encode(goal[None])[0]
            ends += [half(z), half(g)]
            costs.append(((z - g) ** 2).mean(-1))
        return self.choose(*ends, *costs) | {"costs": costs}


def propose(model, frames, past, reference, goal, rng):
    """The authors' 63 candidates: variations on a sequence known to work, and random ones. The original is left out.
    TD-JEPA narrows 255 down to 63: its 16 favorites, then the best of each family in turn."""
    plans, kinds = [], []
    for kind, n in FAMILIES.items():
        for _ in range(n):
            if kind == "shuffled":
                order = rng.permutation(AHEAD)
                if (order == np.arange(AHEAD)).all():
                    order = np.roll(order, 1)
                p = reference.reshape(AHEAD, BLOCK, 2)[order].reshape(-1, 2)
            elif kind.startswith("noisy"):
                p = np.clip(reference + rng.normal(0, float(kind[6:]), reference.shape), -1, 1)
            else:
                p = rng.uniform(-1, 1, reference.shape)
                if kind == "smooth_random":
                    for t in range(1, len(p)):
                        p[t] = .8 * p[t - 1] + .2 * p[t]
            plans.append(p)
            kinds.append(kind)
    plans, m = np.array(plans, np.float32), model.td
    order = np.argsort(((model.futures(m, frames, past, plans)[:, -1] - m.encode(goal[None])[0]) ** 2).mean(-1), kind="stable").tolist()
    keep, rest = order[:16], {k: [i for i in order[16:] if kinds[i] == k] for k in sorted(FAMILIES)}
    while len(keep) < COUNT:
        keep += [q.pop(0) for q in rest.values() if q][:COUNT - len(keep)]
    keep.sort()
    return plans[keep], [kinds[i] for i in keep]


def tail(cost, truth, n):
    """Do the n favorites come in the right order? Rank correlation between imagined and real distances."""
    i = np.argsort(cost, kind="stable")[:n]
    a, b = ranks(cost[i]), ranks(truth[i])
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / math.sqrt((a @ a) * (b @ b)))
