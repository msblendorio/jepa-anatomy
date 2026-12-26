"""The readout: where things are, read from the 192 numbers of a state.

It is NOT part of LeWorldModel, which never says or draws what it imagines: it is our magnifying glass.
It compares a state with thousands of known scenes and averages their positions, giving more weight to
the closest ones (kernel ridge regression). A single linear formula also works on real pictures, but on
imagined states it is about twice as wrong: it relies on tiny differences that the predictor does not keep.

Run `python -m engine.readout` to compute it again (or, for one world: `python -m engine.readout fourroom`).
"""
import os
import numpy as np

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "readout_{}.npz")
KNOWN = {"pusht": 8000, "tworooms": 3000, "fourroom": 4000}  # five free quantities need more examples than two
WIDTH, RIDGE = 400, .03  # chosen on real and imagined states: how far a known scene counts, and smoothing


def closeness(a, b):
    return np.exp(-np.maximum((a ** 2).sum(1)[:, None] + (b ** 2).sum(1) - 2 * a @ b.T, 0) / WIDTH)


def solve(world, z, states):
    """The weights that turn closeness to the known scenes z into positions."""
    y = np.array([world.targets(s) for s in states])
    mean = y.mean(0)
    return np.linalg.solve(closeness(z, z).astype(np.float64) + RIDGE * np.eye(len(z)), y - mean).astype(np.float32), mean.astype(np.float32)


def scenes(world, model, n, seed=0):
    """n random scenes and what the model makes of them."""
    rng = np.random.default_rng(seed)
    states = [world.random(rng) for _ in range(n)]
    z = np.concatenate([model.encode(np.array([world(s).frame() for s in states[i:i + 256]])) for i in range(0, n, 256)])
    return [world(s).state() for s in states], z.astype(np.float16).astype(np.float32)  # as saved


class Readout:
    def __init__(self, world, z, weights, mean, states, linear=()):
        self.world, self.z, self.weights, self.mean = world, z.astype(np.float32), weights, mean
        self.states, self.linear = np.asarray(states), list(map(float, linear))

    @classmethod
    def load(cls, world):
        return cls(world, **np.load(FILE.format(world.name)))

    @classmethod
    def learn(cls, world, model, n=800):
        """For a space just built: a few seconds, a little less precise."""
        states, z = scenes(world, model, n)
        return cls(world, z, *solve(world, z, states), states)

    def above(self, model, level):
        """The same for an upper level of H-JEPA, and its average error on a fifth of the scenes, kept aside."""
        z, cut = model.lift(self.z, 1, level), len(self.z) * 4 // 5
        r = Readout(self.world, z[:cut], *solve(self.world, z[:cut], self.states[:cut]), self.states[:cut])
        return r, np.abs(np.array(r(z[cut:])) - self.states[cut:]).mean(0)

    def __call__(self, z):
        """z (N,192) -> list of N states, with only the readable quantities."""
        return [[float(x) for x in self.world.untargets(row)] for row in closeness(z, self.z) @ self.weights + self.mean]


def fit(world, model, held_out=1000):
    n = KNOWN[world.name]
    states, z = scenes(world, model, n + held_out)
    w, mean = solve(world, z[:n], states[:n])
    y = np.array([world.targets(s) for s in states])
    error = np.abs(closeness(z[n:], z[:n]) @ w + mean - y[n:]).mean(0) * world.size
    # how much a plain linear formula finds: correlation on the scenes left out
    one = lambda v: np.c_[v, np.ones(len(v))].astype(np.float64)
    line = one(z[n:]) @ np.linalg.lstsq(one(z[:n]), y[:n], rcond=None)[0]
    linear = [np.corrcoef(line[:, i], y[n:, i])[0, 1] for i in range(y.shape[1])]
    np.savez_compressed(FILE.format(world.name), z=z[:n].astype(np.float16), weights=w, mean=mean, states=np.array(states[:n], np.float32), linear=np.array(linear))
    return np.round(error, 1), dict(zip(world.labels, np.round(linear, 3).tolist()))


if __name__ == "__main__":
    import sys
    from . import weights
    from .hjepa import open_model
    from .worlds import WORLDS
    for name in sys.argv[1:] or WORLDS:
        w = WORLDS[name]
        error, linear = fit(w, open_model(weights.read(weights.path(name))))
        print(name, "mean error on new scenes, in", w.size, "units:", error, "| linear correlation:", linear)
