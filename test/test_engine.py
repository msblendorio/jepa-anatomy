"""Checks that need no model: physics, drawing, weights reader, planner. Then, if a model is there, the page's requests."""
import io, math, os, pickle, sys, zipfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import server
from engine import weights
from engine.lewm import cem, gelu, sigreg
from engine.worlds import PushT, TwoRoom, denormalize, normalize

# TwoRoom: the wall stops the agent, the door lets it through
e = TwoRoom([90, 150])
for _ in range(10):
    e.step([1, 0])
assert e.p[0] == 99.5
e = TwoRoom([90, 49])
for _ in range(10):
    e.step([1, 0])
assert e.p[0] == 140
assert (TwoRoom([60, 150]).frame()[150, 60] == [255, 0, 0]).all() and (e.frame()[150, 112] == 0).all()

# Push-T: pushing moves the block, moving away from it does not
s = [150., 265., 256., 250., 0., 0., 0.]
near, far = PushT(s), PushT(s)
for _ in range(10):
    near.step([.3, 0])
    far.step([-.1, 0])
assert near.state()[2] > 270 and abs(far.state()[2] - 256) < .01
assert PushT.reached([0, 0, 0, 0, .1], [0, 0, 0, 0, 2 * math.pi - .1]) and not PushT.reached([0, 0, 0, 0, 0], [0, 0, 0, 0, 1])
assert PushT(s).frame().shape == (224, 224, 3)

a = np.random.default_rng(0).standard_normal((4, 5, 2))
assert np.allclose(denormalize(PushT, normalize(PushT, a)), a, atol=1e-6)
assert np.allclose(gelu(np.array([-1., 0, 2], np.float32)), [-.158655, 0, 1.954500], atol=1e-5)

# the planner finds the minimum of a simple function; SIGReg prefers a bell curve to a collapsed cloud
for _, cost, mean in cem(lambda p: ((p - .7) ** 2).sum((1, 2)), 2, 3, np.random.default_rng(0)):
    pass
assert abs(mean - .7).max() < .02
bell = np.random.default_rng(0).standard_normal((128, 32)).astype(np.float32)
assert sigreg(bell) < 2 < 20 < sigreg(bell * .01)

# a weights file that tries to run code is refused
class Evil:
    def __reduce__(self):
        return os.system, ("true",)
f = io.BytesIO()
with zipfile.ZipFile(f, "w") as z:
    z.writestr("w/data.pkl", pickle.dumps(Evil()))
try:
    weights.read(f)
    raise AssertionError("code accepted")
except pickle.UnpicklingError:
    pass
print("OK engine")

for name, w in server.WORLDS.items():
    if not os.path.exists(weights.path(name)):
        print("skipped, model not downloaded:", name)
        continue
    r = {"world": name, "state": w.start, "moves": [w.goal[:2]] * 4, "goal": w.goal}
    d = server.analyze(r)
    assert len(d["frames"]) == 5 and sum(d["err_step"]) < sum(d["still"]), "predicts better than 'nothing changes'"
    for s in (w.start, w.goal, w.random(np.random.default_rng(5))) + (([112, 50],) if name == "tworooms" else ()):  # also in the doorway
        d = server.analyze({**r, "state": list(s), "moves": []})
        assert math.dist(d["read_z"][0][:2], d["states"][0][:2]) < w.size * .04, ("readout", s, d["read_z"])
    assert server.analyze({**r, "moves": []})["err_step"] == []
    normal = server.surprise({**r, "kind": "teleport", "step": 2})
    assert normal["odd"][1] > 3 * normal["normal"][1], "teleportation is a surprise"
    for f, extra in ((server.encoder, {}), (server.action, {"step": 1}), (server.latent, {"seed": 3}), (server.architecture, {})):
        f({**r, **extra})
    grid = server.energy(r)["grid"]
    assert len(grid) == 256 and min(x for x in grid if x is not None) >= 0
    *_, last = server.plan({**r, "rounds": 3, "samples": 60, "attempts": 1})
    assert last["end"]
    for bad in ({"state": [1]}, {"state": [float("nan")] * len(w.start)}, {"moves": [[0, 0]] * 9}, {"world": "../x"}):
        try:
            server.analyze({**r, **bad})
        except ValueError:
            continue
        raise AssertionError(bad)
    print("OK", name)
