"""Checks that need no model: physics, drawing, weights reader, planner. Then, if a model is there, the page's requests."""
import io, math, os, pickle, sys, zipfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import server
from engine import weights
from engine.lewm import cem, gelu, sigreg
from engine.hjepa import horizons
from engine.worlds import FourRoom, PushT, TwoRoom, denormalize, normalize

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

# a space built on the page: closed doors, obstacles, paths; the original class does not change
W = FourRoom.built([None, 168, 56, 168], [[30, 60, 80, 70]])
e = W([90, 56, 60, 180])
for _ in range(20):
    e.step([1, 0])
assert e.p[0] == 103 and FourRoom.doors[0] == 56 and FourRoom.blocks == ()
e = W([50, 40, 60, 180])
for _ in range(30):
    e.step([.1, 1])
assert e.p[1] <= 56.5 and e.p[0] > 50, "stops at the obstacle and slides along it"
assert W.reachable([50, 40], [170, 50]) and not FourRoom.built([None, 168, None, 168]).reachable([50, 40], [170, 50])
assert (W([50, 40, 60, 180]).frame()[65, 50] == 0).all() and (W([50, 40, 60, 180]).frame()[180, 60] == [0, 114, 178]).all()
assert W.free(*W([50, 65, 60, 180]).p), "never starts inside an obstacle"
a, b = FourRoom([60, 60, 60, 180]), FourRoom([60, 60, 60, 180])
for _ in range(60):
    a.step([1, 0])
    b.step([1, 0])
assert a.state() == b.state(), "same scene, same adventures"
h = horizons()  # the published schedule: 21 plans, the top level gives up last four times
assert len(h) == 21 and h[0] == (2, 2, 6) and h[17:] == [(2, 2, 1), (2, 2, 1), (2, 1, 1), (1, 1, 1)]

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
# D-JEPA: rankings, and the authors' 63 candidates
from engine.djepa import FAMILIES, ranks, tail
assert ranks(np.array([3., 1, 2, 1])).tolist() == [1, 0, 2 / 3, 1 / 3] and sum(FAMILIES.values()) == 255
assert tail(np.arange(9.), np.arange(9.) ** 2, 5) > .999 and tail(np.arange(9.), -np.arange(9.), 9) < -.999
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
    if name != "pusht":
        plan = {"doors": [80] if name == "tworooms" else [56, 168, 56, None], "blocks": [[40, 120, 80, 130]]}
        there = server.familiar({"world": name, "layout": plan})
        assert there["original"]["error"] < there["here"]["error"], "a new space is harder"
        assert server.analyze({**r, "layout": plan})["frames"][0] != d["frames"][0]
        steps = list(server.live({**r, "goals": [w.start[:2], w.goal[:2]]}))
        ends = [x for x in steps if x.get("end")]
        assert len(ends) == 2 and ends[0]["done"] and ends[0]["steps"] == 0, "the first goal is where it stands"
        shut = {"doors": [None] * len(w.doors)}
        assert [x for x in server.live({**r, "layout": shut, "goals": [[180, 60]]}) if x.get("end")][0]["blocked"]
        for bad in ({"doors": []}, {"doors": plan["doors"], "blocks": [[0, 0, 0, "x"]]}, {"doors": plan["doors"], "blocks": [[14, 14, 210, 210]]}, 3):
            try:
                server.analyze({**r, "layout": bad})
            except ValueError:
                continue
            raise AssertionError(bad)
    if name == "fourroom":
        levels = server.hierarchy({**r, "moves": [w.goal[:2]] * 8})
        assert [len(x["guess"]) for x in levels["levels"]] == [8, 4, 2]
        red, blue = ([sum(x["error"][i:i + 2]) for x in levels["levels"]] for i in (0, 2))
        assert max(red) < 4 < 20 < blue[0] < blue[1] < blue[2], "the upper levels forget what cannot be controlled"
        assert server.hierarchy({**r, "moves": []})["levels"][2]["guess"] == []
    normal = server.surprise({**r, "kind": "teleport", "step": 2})
    assert normal["odd"][1] > 3 * normal["normal"][1], "teleportation is a surprise"
    for f, extra in ((server.encoder, {}), (server.action, {"step": 1}), (server.latent, {"seed": 3}), (server.architecture, {})):
        f({**r, **extra})
    why = server.action({**r, "step": 0})["energy"]
    assert math.dist(why["done"], why["best"]) < .3 * why["limit"] and why["median"] > 3, "the move made explains the next picture"
    d = server.whatif({**r, "push": 0})
    assert len(d["real"]) == 16 and d["err_fixed"][0] < 1e-3 and server.whatif(r)["real"] != d["real"], "the move made is known"
    if name == "fourroom":
        d = server.whatif({**r, "step": 0, "push": 100})
        assert sum(d["err_fixed"][1:]) < .7 * sum(d["err_plain"][1:]), "the residual carries the current to the other moves"
    hidden = server.latent(r)["hidden"]
    assert hidden[18][1] < 2 * hidden[0][1] and hidden[18][2] > .9, "BatchNorm hides an encoder squeezed by 90%"
    assert hidden[20][1] > 10 * hidden[0][1], "but not a complete collapse"
    grid = server.energy(r)["grid"]
    assert len(grid) == 256 and min(x for x in grid if x is not None) >= 0
    *_, last = server.plan({**r, "rounds": 3, "samples": 60, "attempts": 1})
    assert last["end"]
    for bad in ({"state": [1]}, {"state": [float("nan")] * len(w.start)}, {"moves": [[0, 0]] * 13}, {"world": "../x"}):
        try:
            server.analyze({**r, **bad})
        except ValueError:
            continue
        raise AssertionError(bad)
    print("OK", name)

if weights.ready("djepa"):
    r = {"world": "djepa", "state": PushT.start, "moves": [[190, 240], [215, 250], [260, 250], [300, 255], [330, 260], [350, 290], [340, 330]]}
    d = server.decide(r)
    assert len(d["tries"]) == 63 and all(sorted(x) == list(range(63)) for x in d["order"].values()) and max(map(abs, d["correction"])) <= .2
    good = [t["ok"] for t in d["tries"]]
    assert 0 < sum(good) < 63 and np.mean([good[i] for i in d["order"]["td"][:16]]) > np.mean(good), "the favorites work more often than the average attempt"
    m, rng = server.Lab.of(r).chooser, np.random.default_rng(0)
    x = [rng.standard_normal(s).astype(np.float32) for s in ((63, 192), 192, (63, 192), 192, 63, 63)]
    p = rng.permutation(63)
    assert np.allclose(m.correct(*x)[p], m.correct(x[0][p], x[1], x[2][p], x[3], x[4][p], x[5][p]), atol=1e-5), "the order of the candidates does not matter"
    assert len(list(server.contest({**r, "scenes": 2}))) == 2
    for f, bad in ((server.decide, {"moves": r["moves"][:2]}), (server.decide, {"world": "pusht"}), (server.contest, {"scenes": 0})):
        try:
            list(f({**r, **bad}))
        except ValueError:
            continue
        raise AssertionError(bad)
    print("OK djepa")
else:
    print("skipped, model not downloaded: djepa")

if weights.ready("text") and os.path.exists(os.path.join(server.HERE, "text_results.json")):
    m, x = server.language(), server.measures()["examples"]
    for t in ("a  5 b", "it's 12 dogs, OK?\n", "perché\t~([a-z])&{3,}"):
        assert m.tok.decode(m.tok.encode(t)) == t
    ids, cache = m.tok.encode(x[0][0]), []
    m.states(ids[:3], "jepa", cache)
    assert np.allclose(m.states(ids[3:], "jepa", cache), m.states(ids, "jepa")[3:], atol=1e-2), "reading in two goes changes nothing"
    for k, want in server.measures()["models"].items():  # the app finds again what was measured after training
        pairs = [(m.embed(a, k), m.embed(b, k)) for a, b in x[:40]]
        for how in ("jepa", "last", "mean"):
            assert abs(np.mean([server.near(a, b, how) for a, b in pairs]) - want[how]["same"]) < .03, (k, how)
    out = list(server.write({"sentence": x[0][0], "heat": 10, "seed": 1}))
    assert {e["kind"] for e in out} == {"standard", "jepa"} and all(len(e["top"]) == 5 for e in out)
    assert {e["kind"] for e in server.write({"sentence": "The sea is", "free": True})} == {"original"}
    assert abs(server.alike({"a": x[0][0], "b": x[0][0]})["jepa"]["last"]["near"] - 1) < 1e-4
    assert np.shape(server.views({"seed": 1})["near"]["jepa"]) == (10, 10)
    for bad in ("", 3, "x" * 301):
        try:
            next(server.write({"sentence": bad}))
        except ValueError:
            continue
        raise AssertionError(bad)
    print("OK text")
else:
    print("skipped, model not downloaded or twins not trained: text")
