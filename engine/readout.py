"""The readout: where things are, read from the 192 numbers of a state.

It is NOT part of LeWorldModel, which never says or draws what it imagines: it is our magnifying glass.
It compares a state with thousands of known scenes and averages their positions, giving more weight to
the closest ones (kernel ridge regression). A single linear formula also works on real pictures, but on
imagined states it is about twice as wrong: it relies on tiny differences that the predictor does not keep.

Run `python -m engine.readout` to compute it again.
"""
import os
import numpy as np

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "readout_{}.npz")
KNOWN = {"pusht": 8000, "tworooms": 3000}  # five free quantities need more examples than two
WIDTH, RIDGE = 400, .03  # chosen on real and imagined states: how far a known scene counts, and smoothing


def closeness(a, b):
    return np.exp(-np.maximum((a ** 2).sum(1)[:, None] + (b ** 2).sum(1) - 2 * a @ b.T, 0) / WIDTH)


class Readout:
    def __init__(self, world):
        d = np.load(FILE.format(world.name))
        self.world, self.z, self.weights, self.mean = world, d["z"].astype(np.float32), d["weights"], d["mean"]
        self.states, self.linear = d["states"], d["linear"].tolist()

    def __call__(self, z):
        """z (N,192) -> list of N states, with only the readable quantities."""
        return [[float(x) for x in self.world.untargets(row)] for row in closeness(z, self.z) @ self.weights + self.mean]


def fit(world, model, held_out=1000):
    rng, n = np.random.default_rng(0), KNOWN[world.name]
    states = [world.random(rng) for _ in range(n + held_out)]
    z = np.concatenate([model.encode(np.array([world(s).frame() for s in states[i:i + 256]])) for i in range(0, len(states), 256)])
    z = z.astype(np.float16).astype(np.float32)  # as saved
    y = np.array([world.targets(world(s).state()) for s in states])
    known, new, mean = z[:n], z[n:], y[:n].mean(0)
    w = np.linalg.solve(closeness(known, known).astype(np.float64) + RIDGE * np.eye(n), y[:n] - mean)
    error = np.abs(closeness(new, known) @ w + mean - y[n:]).mean(0) * world.size
    # how much a plain linear formula finds: correlation on the scenes left out
    one = lambda v: np.c_[v, np.ones(len(v))].astype(np.float64)
    line = one(new) @ np.linalg.lstsq(one(known), y[:n], rcond=None)[0]
    linear = [np.corrcoef(line[:, i], y[n:, i])[0, 1] for i in range(y.shape[1])]
    np.savez_compressed(FILE.format(world.name), z=known.astype(np.float16), weights=w.astype(np.float32), mean=mean.astype(np.float32),
                        states=np.array(states[:600], np.float32), linear=np.array(linear))
    return np.round(error, 1), dict(zip(world.labels, np.round(linear, 3).tolist()))


if __name__ == "__main__":
    from . import weights
    from .lewm import LeWM
    from .worlds import WORLDS
    for w in WORLDS.values():
        error, linear = fit(w, LeWM(weights.read(weights.path(w.name))))
        print(w.name, "mean error on new scenes, in", w.size, "units:", error, "| linear correlation:", linear)
