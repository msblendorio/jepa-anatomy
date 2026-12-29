"""JEPA Anatomy: local server. Start it with python server.py, then open http://127.0.0.1:8430"""
import base64
import io
import json
import math
import os
import subprocess
import sys
import threading
import time
import webbrowser
from contextvars import ContextVar
from functools import cached_property, lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from engine import weights
from engine.djepa import AHEAD, DJEPA, PAST, propose, tail
from engine.hjepa import BUDGET, HJEPA, REPLAN, horizons, open_model, plan as plan_levels, schedule
from engine.lewm import cem, distance, epps_pulley, sigreg
from engine.readout import Readout
from engine.text import END, HERE, Text, near
from engine.worlds import BLOCK, WORLDS, PushT, denormalize, normalize, pygame

PORT = int(os.environ.get("PORT", 8430))
WEB = Path(__file__).parent / "web"
MAX_MOVES = 12
BATCH = 128  # the batch size used in training
LAMBDA = {"fourroom": 0.18}  # weight of SIGReg in the published training configurations; 0.09 in LeWM
LANG = ContextVar("lang", default="it")
SCENES = {**WORLDS, "djepa": PushT}  # D-JEPA lives in Push-T too


def tx(it, en):
    return en if LANG.get() == "en" else it


def png(frame):
    f = io.BytesIO()
    pygame.image.save(pygame.image.frombuffer(frame.tobytes(), frame.shape[1::-1], "RGB"), f, "frame.png")
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()


def rounded(a, d=4):
    return np.round(np.asarray(a, np.float64), d).tolist()


class Lab:
    """A world with its trained model. A space built on the page is another Lab, with the same model."""
    loaded, lock, chooser = {}, threading.RLock(), None

    def __init__(self, world, model, readout):
        self.world, self.model, self.readout, self.rooms = world, model, readout, {}

    @classmethod
    def of(cls, r):
        name = r.get("world")
        if name not in SCENES:
            raise ValueError(tx("Mondo sconosciuto", "Unknown world"))
        with cls.lock:
            if name not in cls.loaded:
                if not weights.ready(name):
                    raise ValueError(tx("Modello non ancora scaricato", "Model not downloaded yet"))
                w = weights.read(weights.path(name))
                chooser = DJEPA(w) if name == "djepa" else None
                cls.loaded[name] = cls(SCENES[name], chooser.lewm if chooser else open_model(w), Readout.load(SCENES[name]))
                cls.loaded[name].chooser = chooser
            lab = cls.loaded[name]
            plan = layout(lab.world, r.get("layout"))
            if not plan:
                return lab
            key = json.dumps(plan, sort_keys=True)
            if key not in lab.rooms:
                if len(lab.rooms) >= 8:
                    lab.rooms.pop(next(iter(lab.rooms)))
                world = lab.world.built(**plan)
                if world.places()[2].sum() < 200:
                    raise ValueError(tx("Troppi ostacoli: lascia più spazio libero.", "Too many obstacles: leave more free space."))
                lab.rooms[key] = cls(world, lab.model, Readout.learn(world, lab.model))
            return lab.rooms[key]

    @cached_property
    def levels(self):
        """For each level of H-JEPA: its readout and its average error."""
        return [self.readout.above(self.model, n) for n in (1, 2, 3)]

    @cached_property
    def hidden_collapse(self):
        """The encoder fades out before the projector: squeeze, what SIGReg says after it, differences left after it.
        BatchNorm works as in training, on the batch: it turns the volume back up."""
        x = self.model.encode(np.array([self.world(s).frame() for s in self.readout.states[:BATCH]]), project=False)
        out = []
        for k in np.linspace(0, 1, 21):
            z = self.model.mlp_bn("projector", x.mean(0) + (x - x.mean(0)) * np.float32(1 - k), training=True)
            out.append([float(k), sigreg(z), float(np.sqrt(z.var(0).sum()))])
        return [[k, s, spread / out[0][2]] for k, s, spread in out]


def layout(world, x):
    """Checks the floor plan coming from the page. None = the original one."""
    if x is None:
        return None
    if world.name == "pusht" or not isinstance(x, dict):
        raise ValueError(tx("Questo spazio non si può modificare", "This space cannot be changed"))
    doors, blocks = x.get("doors"), x.get("blocks", [])
    if not isinstance(doors, list) or len(doors) != len(world.doors) or not isinstance(blocks, list) or len(blocks) > 8:
        raise ValueError(tx("Dati non validi: ", "Invalid data: ") + "layout")
    fixed = []
    for i, d in enumerate(doors):
        low, high = (16, 208) if not world.cross else (15, 106) if i % 2 == 0 else (118, 209)  # a door stays in its stretch of wall
        fixed.append(None if d is None else round(min(max(numbers([d], 1, "doors")[0], low + world.half), high - world.half)))
    rects = []
    for b in blocks:
        x0, y0, x1, y1 = (min(max(round(v), 14), 210) for v in numbers(b, 4, "blocks"))
        if x1 - x0 >= 4 and y1 - y0 >= 4:
            rects.append([x0, y0, x1, y1])
    plan = {"doors": fixed, "blocks": rects, "middle": x.get("middle") is not False, "distractor": x.get("distractor") is not False}
    return None if plan == {"doors": list(world.doors), "blocks": [], "middle": True, "distractor": True} else plan


def numbers(x, n, what):
    """Checks a list of numbers coming from the page."""
    if not isinstance(x, list) or len(x) != n or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in x):
        raise ValueError(tx("Dati non validi: ", "Invalid data: ") + what)
    return [float(v) for v in x]


def integer(r, key, default, low, high):
    v = r.get(key, default)
    if not isinstance(v, int) or not low <= v <= high:
        raise ValueError(tx("Dati non validi: ", "Invalid data: ") + key)
    return v


def scene(lab, r):
    """The starting state and the points to head to, as set on the page."""
    points = r.get("moves", [])
    if not isinstance(points, list) or len(points) > MAX_MOVES:
        raise ValueError(tx(f"Al massimo {MAX_MOVES} mosse", f"At most {MAX_MOVES} moves"))
    return numbers(r.get("state"), len(lab.world.start), "state"), [numbers(p, 2, "moves") for p in points]


def simulate(lab, state, points):
    """The real world: one frame every five moves. Returns states, frames and actions (T,5,2)."""
    e = lab.world(state)
    states, frames, actions = [e.state()], [e.frame()], []
    for p in points:
        block = []
        for _ in range(BLOCK):
            block.append(e.towards(*p))
            e.step(block[-1])
        actions.append(block)
        states.append(e.state())
        frames.append(e.frame())
    return states, np.array(frames), np.array(actions, np.float32).reshape(-1, BLOCK, 2)


def one_step(lab, z, a):
    """Each state predicted from the true ones before it (at most three)."""
    H, c = lab.model.history, lab.model.embed_action(a[None])
    return np.array([lab.model.predict(z[None, max(0, t + 1 - H):t + 1], c[:, max(0, t + 1 - H):t + 1])[0, -1]
                     for t in range(len(a))]).reshape(-1, lab.model.dim)


def analyze(r):
    """The whole path: real frames and states, states predicted one step ahead, states imagined from the first frame only."""
    lab = Lab.of(r)
    states, frames, moves = simulate(lab, *scene(lab, r))
    t0 = time.perf_counter()
    z = lab.model.encode(frames)
    t1 = time.perf_counter()
    a = normalize(lab.world, moves)
    step = one_step(lab, z, a)
    dream = lab.model.rollout(z[None, :1], a[None])[0]
    t2 = time.perf_counter()
    return {"states": rounded(states), "frames": [png(f) for f in frames], "z": rounded(z, 3), "dream": rounded(dream, 3), "step": rounded(step, 3),
            "moves": rounded(moves), "inputs": rounded(a, 3), "read_z": rounded(lab.readout(z)), "read_dream": rounded(lab.readout(dream)),
            "read_step": rounded(lab.readout(step)) if len(step) else [],
            "err_step": rounded(distance(step, z[1:])), "err_dream": rounded(distance(dream[1:], z[1:])), "still": rounded(distance(z[1:], z[:1])),
            "ms": {"encode": (t1 - t0) * 1000 / len(z), "predict": (t2 - t1) * 1000 / max(1, 2 * len(a))}}


def encoder(r):
    """Where the summary token looks, layer by layer and head by head."""
    lab, trace = Lab.of(r), []
    frame = lab.world(numbers(r.get("state"), len(lab.world.start), "state")).frame()
    z = lab.model.encode(frame[None], trace)
    return {"frame": png(frame), "linear": lab.readout.linear, "known": len(lab.readout.z), "z": rounded(z[0], 3), "attention": rounded([a[0] for a in trace], 5)}


def action(r):
    """What the action does: the same past, sixteen different directions. Then the opposite question:
    knowing the picture that came next, which move explains it? Energy = distance between predicted and true state."""
    lab = Lab.of(r)
    state, points = scene(lab, r)
    if not points:
        raise ValueError(tx("Aggiungi almeno una mossa sulla scena.", "Add at least one move on the scene."))
    t = integer(r, "step", 0, 0, len(points) - 1)
    states, frames, moves = simulate(lab, state, points)
    m, H = lab.model, lab.model.history
    after = m.encode(frames[t + 1][None])[0]
    z, a, past = m.encode(frames[:t + 1]), normalize(lab.world, moves), slice(max(0, t + 1 - H), t + 1)
    force = .2 if lab.world.name == "pusht" else 1.0
    angles = np.arange(16) * math.pi / 8
    tries = np.array([[0, 0]] + [[math.cos(x) * force, math.sin(x) * force] for x in angles], np.float32)
    real, seen = [], []
    for d in tries:
        e = lab.world(state)
        for b in moves[:t]:
            for x in b:
                e.step(x)
        for _ in range(BLOCK):
            e.step(d)
        real.append(e.state())
        seen.append(e.frame())
    acts = np.repeat(a[None, past], len(tries), 0)
    acts[:, -1] = normalize(lab.world, np.repeat(tries[:, None], BLOCK, 1))
    guess = m.predict(np.repeat(z[None, past], len(tries), 0), m.embed_action(acts))[:, -1]
    n, limit = 17, .35 if lab.world.name == "pusht" else 1.0  # the longest move of a click
    ticks = np.linspace(-limit, limit, n)
    every = np.array([[x, y] for y in ticks for x in ticks], np.float32)
    inside = np.flatnonzero(np.linalg.norm(every, axis=1) <= limit * 1.001)
    acts = np.repeat(a[None, past], len(inside), 0)
    acts[:, -1] = normalize(lab.world, np.repeat(every[inside, None], BLOCK, 1))
    costs, grid = distance(m.predict(np.repeat(z[None, past], len(inside), 0), m.embed_action(acts))[:, -1], after), [None] * (n * n)
    for i, x in zip(inside, costs):
        grid[i] = round(float(x), 2)
    trace = []
    c = m.embed_action(a[None, past])
    m.predict(z[None, past], c, trace)
    size = lambda v: float(np.linalg.norm(v[0, -1]))
    return {"at": rounded(states[t]), "frame": png(frames[t]), "real": rounded(real), "guess": rounded(lab.readout(guess)),
            "read": rounded(lab.readout(m.encode(np.array(seen)))),
            "moves": rounded(moves[t]), "inputs": rounded(a[t], 3), "embedding": rounded(c[0, -1], 3),
            "layers": [{"att": size(x["att"]), "mlp": size(x["mlp"]), "attention": rounded(x["attention"][0, :, -1])} for x in trace],
            "energy": {"n": n, "limit": limit, "grid": grid, "done": rounded(moves[t].mean(0)), "best": rounded(every[inside[costs.argmin()]]), "median": float(np.median(costs))}}


def whatif(r):
    """A hidden current pushes the agent. Seeing where one move ended up, where would the others have ended up?
    Residual reuse (Counterfactual World Models, arXiv:2611.24778): what the model got wrong about the move made
    is added to its prediction for each other move."""
    lab = Lab.of(r)
    state, points = scene(lab, r)
    if not points:
        raise ValueError(tx("Aggiungi almeno una mossa sulla scena.", "Add at least one move on the scene."))
    t, push, way = integer(r, "step", 0, 0, len(points) - 1), integer(r, "push", 50, 0, 100), math.radians(integer(r, "way", 90, 0, 359))
    states, frames, moves = simulate(lab, state, points)
    m, H = lab.model, lab.model.history
    z, a, past = m.encode(frames[:t + 1]), normalize(lab.world, moves), slice(max(0, t + 1 - H), t + 1)
    # moves at 60% and current up to 40% of the longest move: together they never exceed what the world allows
    top, (x, y) = .35 if lab.world.name == "pusht" else 1.0, moves[t].mean(0)
    angles = math.atan2(y, x) + np.arange(16) * math.pi / 8  # the first is the move made
    tries = np.stack([np.cos(angles), np.sin(angles)], 1).astype(np.float32) * .6 * top
    current = np.array([math.cos(way), math.sin(way)], np.float32) * .4 * top * push / 100
    real, seen = [], []
    for d in tries:
        e = lab.world(state)
        for x in moves[:t].reshape(-1, 2):
            e.step(x)
        for _ in range(BLOCK):
            e.step(d + current)
        real.append(e.state())
        seen.append(e.frame())
    after = m.encode(np.array(seen))
    acts = np.repeat(a[None, past], len(tries), 0)
    acts[:, -1] = normalize(lab.world, np.repeat(tries[:, None], BLOCK, 1))
    plain = m.predict(np.repeat(z[None, past], len(tries), 0), m.embed_action(acts))[:, -1]
    fixed = plain + (after[0] - plain[0])
    return {"at": rounded(states[t]), "frame": png(frames[t]), "real": rounded(real), "plain": rounded(lab.readout(plain)), "fixed": rounded(lab.readout(fixed)),
            "err_plain": rounded(distance(plain, after)), "err_fixed": rounded(distance(fixed, after))}


def latent(r):
    """The map of the latent space, and what SIGReg sees."""
    lab = Lab.of(r)
    states, frames, moves = simulate(lab, *scene(lab, r))
    z = lab.model.encode(frames)
    a = normalize(lab.world, moves)
    dream = lab.model.rollout(z[None, :1], a[None])[0]
    s = lab.readout.z[:min(600, len(lab.readout.states))]
    center = s.mean(0)
    _, sv, axes = np.linalg.svd(s - center, full_matrices=False)
    on_map = lambda v: rounded((v - center) @ axes[:2].T, 3)
    seed = integer(r, "seed", 0, 0, 10 ** 6)
    ways = np.random.default_rng(seed).standard_normal((lab.model.dim, 3)).astype(np.float32)
    ways /= np.linalg.norm(ways, axis=0)
    batch = s[:BATCH]
    error = float(((one_step(lab, z, a) - z[1:]) ** 2).mean()) if len(a) else None
    collapse = []
    for k in np.linspace(0, 1, 21):
        collapse.append([float(k), None if error is None else error * (1 - k) ** 2, sigreg(batch * np.float32(1 - k))])
    ideal = np.random.default_rng(1).standard_normal(batch.shape).astype(np.float32)
    return {"map": on_map(s), "states": rounded(lab.readout.states[:len(s)], 2), "path": on_map(z), "dream": on_map(dream),
            "share": rounded(sv ** 2 / (sv ** 2).sum()), "collapse": collapse, "hidden": lab.hidden_collapse, "ideal": sigreg(ideal), "lambda": LAMBDA.get(lab.world.name, .09),
            "projections": rounded((s @ ways).T, 3), "normality": rounded(epps_pulley(batch @ ways), 3),
            "n": len(s)}


def surprise(r):
    """Something impossible happens after a move: does the model notice?"""
    lab = Lab.of(r)
    state, points = scene(lab, r)
    if not points:
        raise ValueError(tx("Aggiungi almeno una mossa sulla scena.", "Add at least one move on the scene."))
    kind, at = r.get("kind"), integer(r, "step", 1, 1, len(points))
    if kind not in ("teleport", "block", "color", "freeze") or kind == "block" and lab.world.name != "pusht":
        raise ValueError(tx("Evento sconosciuto", "Unknown event"))
    states, frames, moves = simulate(lab, state, points)
    odd, e = [frames[0]], lab.world(state)
    for t, b in enumerate(moves, 1):
        for x in b:
            e.step(x)
        if t == at:
            s, size = e.state(), lab.world.size
            if kind == "color":
                e.recolor((255, 165, 0))
            elif kind == "teleport":  # to the other half, same height
                s[0] = size * (.75 if s[0] < size / 2 else .25)
                e.set(s)
            elif kind == "block":
                s[2], s[3] = (120 if s[2] > 256 else 390), (150 if s[3] > 256 else 360)
                e.set(s)
        odd.append(odd[-1] if kind == "freeze" and t == at else e.frame())
    odd, a = np.array(odd), normalize(lab.world, moves)
    z, zo = lab.model.encode(frames), lab.model.encode(odd)
    return {"frames": [png(f) for f in odd], "normal": rounded(distance(one_step(lab, z, a), z[1:])),
            "odd": rounded(distance(one_step(lab, zo, a), zo[1:]))}


def energy(r):
    """Distance from the goal, in the latent space, for every position of the agent (or of the block)."""
    lab, n = Lab.of(r), 16
    size = len(lab.world.start)
    state, goal = numbers(r.get("state"), size, "state"), numbers(r.get("goal"), size, "goal")
    i = 2 if r.get("what") == "block" and size > 2 else 0  # the block, or the distractor
    places, frames = [], []
    for y in range(n):
        for x in range(n):
            s = list(state)
            s[i:i + 2] = [(x + .5) * lab.world.size / n, (y + .5) * lab.world.size / n]
            e = lab.world(s)
            if math.dist(e.state()[i:i + 2], s[i:i + 2]) < lab.world.size / n / 4:  # otherwise there is a wall
                places.append(y * n + x)
                frames.append(e.frame())
    g = lab.model.encode(lab.world(goal).frame()[None])
    grid = [None] * (n * n)
    for p, d in zip(places, distance(lab.model.encode(np.array(frames)), g)):
        grid[p] = round(float(d), 2)
    return {"n": n, "grid": grid}


def plan(r):
    """Planning: imagine many futures, keep the closest to the goal, act, look again."""
    lab = Lab.of(r)
    W, m, size = lab.world, lab.model, len(lab.world.start)
    state, goal = numbers(r.get("state"), size, "state"), numbers(r.get("goal"), size, "goal")
    rounds, samples = integer(r, "rounds", 30, 1, 60), integer(r, "samples", 300, 40, 600)
    horizon, attempts = integer(r, "horizon", 5, 1, 8), integer(r, "attempts", 2, 1, 5)
    rng = np.random.default_rng(integer(r, "seed", 42, 0, 10 ** 6))
    e, target = W(state), W(goal)
    goal = target.state()
    zg = m.encode(target.frame()[None])[0]
    z, moves, done = m.encode(e.frame()[None]), 0, W.reached(e.state(), goal)
    yield {"start": png(e.frame()), "goal": png(target.frame()), "energy": float(distance(z[0], zg)), "done": done}
    for attempt in range(attempts):
        if done:
            break
        futures = lambda p: m.rollout(np.repeat(z[None], len(p), 0), p)
        for k, (plans, costs, mean) in enumerate(cem(lambda p: distance(futures(p)[:, -1], zg), horizon, BLOCK * 2, rng, samples, samples // 10, rounds)):
            shown = np.concatenate([mean[None], plans[:: max(1, samples // 24)]])
            seen = futures(shown)
            read = lab.readout(seen.reshape(-1, m.dim))
            paths = [read[i:i + horizon + 1] for i in range(0, len(read), horizon + 1)]
            yield {"attempt": attempt, "round": k + 1, "best": float(costs[0]), "elite": float(costs[:samples // 10].mean()), "all": float(costs.mean()),
                   "paths": rounded([[s[:2] for s in p] for p in paths], 1), "imagined": rounded(paths[0], 3)}
        for block in denormalize(W, mean):
            trail = []
            for x in block:
                e.step(x)
                trail.append(e.state())
                moves += 1
                if done := bool(W.reached(e.state(), goal)):
                    break
            z = m.encode(e.frame()[None])
            yield {"attempt": attempt, "moves": moves, "trail": rounded(trail, 2), "frame": png(e.frame()), "energy": float(distance(z[0], zg)), "done": done}
            if done:
                break
    yield {"end": True, "done": done, "moves": moves}


def hierarchy(r):
    """What each level of H-JEPA foresees along the moves, and what it remembers of a scene."""
    lab = Lab.of(r)
    m = lab.model
    if not isinstance(m, HJEPA):
        raise ValueError(tx("Questo modello ha un solo livello", "This model has a single level"))
    states, frames, moves = simulate(lab, *scene(lab, r))
    z, out = m.encode(frames), []
    c = m.embed_action(normalize(lab.world, moves)[None])[0]
    for n, u in enumerate(m.levels, 1):
        if n > 1:  # half of the states, and each action sums up two of the level below
            z, c = u.encode(z[::2]), u.embed_action(u.sum_up(c[:len(c) // 2 * 2].reshape(-1, 2, m.dim))) if len(c) > 1 else c[:0]
            z = z[:len(c) + 1]
        guess = np.array([u.predict(z[None, t:t + 1], c[None, t:t + 1])[0, 0] for t in range(len(c))]).reshape(-1, m.dim)
        read, error = lab.levels[n - 1]
        out.append({"every": 2 ** (n - 1), "read": rounded(read(z)), "guess": rounded(read(guess)) if len(c) else [], "error": rounded(error, 2),
                    "gap": rounded(distance(guess, z[1:])), "still": rounded(distance(z[1:], z[:-1])), "params": int(u.n_params if n > 1 else m.n_params - sum(x.n_params for x in m.levels[1:]))})
    chance = np.abs(lab.readout.states - lab.readout.states.mean(0)).mean(0)
    return {"levels": out, "chance": rounded(chance, 1), "frames": [png(f) for f in frames], "states": rounded(states)}


def familiar(r):
    """How well the model foresees in this space, compared with the original one: ten short random walks in each."""
    def walk(lab):
        rng, wrong, still = np.random.default_rng(0), [], []
        for _ in range(10):
            points = [lab.world.place(rng) for _ in range(4)]
            _, frames, moves = simulate(lab, lab.world.random(rng), points)
            z = lab.model.encode(frames)
            wrong.append(distance(one_step(lab, z, normalize(lab.world, moves)), z[1:]).mean())
            still.append(distance(z[1:], z[:-1]).mean())
        return {"error": float(np.mean(wrong)), "still": float(np.mean(still))}
    here, base = Lab.of(r), Lab.of({"world": r.get("world")})
    return {"here": walk(here), "original": walk(base)}


def live(r):
    """The agent on its own: it looks, plans, moves a little, looks again, one goal after the other."""
    lab = Lab.of(r)
    W, m = lab.world, lab.model
    if W.name == "pusht":
        raise ValueError(tx("Disponibile solo nei mondi a stanze", "Available only in the worlds with rooms"))
    e, rng = W(numbers(r.get("state"), len(W.start), "state")), np.random.default_rng(integer(r, "seed", 42, 0, 10 ** 6))
    goals = r.get("goals", [])
    if not isinstance(goals, list) or len(goals) > 5:
        raise ValueError(tx("Al massimo 5 obiettivi", "At most 5 goals"))
    goals = [W.nearest(numbers(g, 2, "goals")).tolist() for g in goals]
    while len(goals) < 3 and not r.get("goals"):  # none given: it gets three at random, one far from the other
        p = W.place(rng)
        if math.dist(p, goals[-1] if goals else e.p) > 60 and W.reachable(e.p, p):
            goals.append(p)
    deep = isinstance(m, HJEPA) and r.get("levels") != 1
    budget = BUDGET if isinstance(m, HJEPA) else 100
    yield {"goals": rounded(goals, 1), "frame": png(e.frame()), "budget": budget}
    for i, g in enumerate(goals):
        if not W.reachable(e.p, g):
            yield {"goal": i, "end": True, "blocked": True}
            continue
        zg, steps, done = m.encode(W([*g, *e.state()[2:]]).frame()[None])[0], 0, W.reached(e.state(), g)
        while steps < budget and not done:
            z, call = m.encode(e.frame()[None])[0], steps // REPLAN
            shown = []
            if deep:
                for x in plan_levels(m, z, zg, horizons()[call], rng):
                    read = lab.levels[x["level"] - 1][0]
                    path = lambda v: rounded([s[:2] for s in read(v)], 1)
                    shown.append({"level": x["level"], "path": path(x["states"]), "others": [path(o) for o in x["others"]]})
                acts = x["actions"]
            else:
                ahead = schedule(BUDGET // REPLAN, 23)[call] if isinstance(m, HJEPA) else 5
                start, last = z[None, None], 2 if ahead > 1 else 1
                dream = lambda a: m.rollout(np.repeat(start, len(a), 0), a, history=1 if isinstance(m, HJEPA) else None)
                for plans, _, acts in cem(lambda a: distance(dream(a)[:, -last:], zg).sum(1), ahead, BLOCK * 2, rng, 300, 30, 15):
                    pass
                seen = dream(np.concatenate([acts[None], plans[1::25]]))
                path = [rounded([s[:2] for s in lab.readout(v)], 1) for v in seen]
                shown.append({"level": 1, "path": path[0], "others": path[1:]})
            yield {"goal": i, "steps": steps, "plan": shown, "energy": float(distance(z, zg))}
            for block in denormalize(W, acts[:REPLAN // BLOCK]):
                trail = []
                for a in block:
                    e.step(a)
                    trail.append(e.state()[:2])
                    steps += 1
                    if done := bool(W.reached(e.state(), g)):
                        break
                yield {"goal": i, "steps": steps, "trail": rounded(trail, 1), "frame": png(e.frame())}
                if done:
                    break
        yield {"goal": i, "end": True, "done": done, "steps": steps}


def architecture(r):
    m = Lab.of(r).model
    count = lambda *names: int(sum(v.size for k, v in m.w.items() if k.startswith(names) and "running_" not in k))
    return {"dim": m.dim, "patch": m.patch, "history": m.history, "enc_layers": m.enc_layers, "enc_heads": m.enc_heads, "pred_layers": m.pred_layers,
            "pred_heads": m.pred_heads, "levels": len(getattr(m, "levels", [m])), "params": {"encoder": count("encoder.", "projector."), "action": count("action_encoder."),
                                                   "predictor": count("predictor.", "pred_proj."), "total": int(m.n_params)}}


def chooser(r):
    lab = Lab.of(r)
    if not lab.chooser:
        raise ValueError(tx("Disponibile solo con D-JEPA", "Available only with D-JEPA"))
    return lab


def compare(m, before, past, reference, goal, frames, rng):
    """The authors' protocol: 63 candidates, everyone picks one, then all 63 are really carried out from the same scene."""
    picture = PushT(goal).frame()
    plans, kinds = propose(m, frames, past, reference, picture, rng)
    d, ends = m.decide(frames, past, plans, picture), []
    for p in plans:
        e = PushT(before)
        for a in p:
            e.step(a)
        ends.append(e)
    return kinds, d, ends, [bool(PushT.reached(e.state(), goal)) for e in ends], picture


def decide(r):
    """One decision, seen up close. The first two moves are the past, the next five show that the goal can be reached."""
    lab = chooser(r)
    state, points = scene(lab, r)
    if len(points) <= PAST:
        raise ValueError(tx(f"Servono almeno {PAST + 1} mosse: le prime {PAST} sono il passato.", f"At least {PAST + 1} moves are needed: the first {PAST} are the past."))
    states, frames, moves = simulate(lab, state, points[:PAST + AHEAD])
    reference = np.zeros((AHEAD, BLOCK, 2), np.float32)  # fewer moves: it waits
    reference[:len(moves) - PAST] = moves[PAST:]
    e = lab.world(states[PAST])
    for a in reference.reshape(-1, 2):
        e.step(a)
    goal, m = e.state(), lab.chooser
    kinds, d, ends, ok, picture = compare(m, states[PAST], moves[:PAST], reference.reshape(-1, 2), goal, frames[:PAST + 1], np.random.default_rng(integer(r, "seed", 0, 0, 10 ** 6)))
    seen = np.array([x.frame() for x in ends])
    gaps = {}
    for name, model, cost in (("lewm", m.lewm, d["costs"][0]), ("td", m.td, d["costs"][1])):
        truth = ((model.encode(seen) - model.encode(picture[None])) ** 2).mean(-1)
        gaps[name] = [tail(cost, truth, n) for n in (63, 16)]
    scores = {"lewm": d["ranks"][0], "td": d["ranks"][1], "base": d["mix"], "djepa": d["score"]}
    return {"frame": png(frames[PAST]), "at": rounded(states[PAST]), "goal": rounded(goal), "goal_frame": png(picture), "used": d["used"], "correction": rounded(d["correction"]),
            "tries": [{"kind": k, "ok": o, "end": rounded(x.state(), 1)} for k, o, x in zip(kinds, ok, ends)],
            "order": {k: np.argsort(v, kind="stable").tolist() for k, v in scores.items()}, "frames": {k: png(seen[d[k]]) for k in scores}, "gaps": gaps}


def contest(r):
    """Many random scenes: who picks an action that works more often?"""
    m, scenes, rng = chooser(r).chooser, integer(r, "scenes", 20, 1, 200), np.random.default_rng(integer(r, "seed", 0, 0, 10 ** 6))
    while scenes:
        e, frames, acts = PushT(PushT.random(rng)), [], []  # someone pushes the block around for a while: what they obtained is the goal
        for t in range(PAST + AHEAD):
            if t <= PAST:
                frames.append(e.frame())
            if t == PAST:
                before = e.state()
            p = np.array(e.state()[2:4]) + rng.normal(0, 45, 2)
            for _ in range(BLOCK):
                acts.append(e.towards(*p))
                e.step(acts[-1])
        if math.dist(e.state()[2:4], before[2:4]) < 25:
            continue
        acts = np.array(acts, np.float32)
        kinds, d, ends, ok, _ = compare(m, before, acts[:PAST * BLOCK].reshape(PAST, BLOCK, 2), acts[PAST * BLOCK:], e.state(), np.array(frames), rng)
        if any(ok) and not all(ok):  # otherwise there is nothing to choose
            scenes -= 1
            yield {"ok": {k: ok[d[k]] for k in ("lewm", "td", "base", "djepa")}, "chance": float(np.mean(ok)), "used": d["used"]}


def language():
    with Lab.lock:
        if "text" not in Lab.loaded:
            if not weights.ready("text"):
                raise ValueError(tx("Modello non ancora scaricato", "Model not downloaded yet"))
            if not os.path.exists(os.path.join(HERE, "text_results.json")):
                raise ValueError(tx("I due gemelli non sono ancora addestrati: avvia train/run.sh dal terminale (usa la GPU per una o due ore).", "The two twins are not trained yet: start train/run.sh from the terminal (it uses the GPU for one to two hours)."))
            Lab.loaded["text"] = Text.load(weights.path("text"), weights.path("text", weights.TOKENIZER[0]))
        return Lab.loaded["text"]


@lru_cache
def measures():
    with open(os.path.join(HERE, "text_results.json"), encoding="utf-8") as f:
        return json.load(f)


KINDS = ("original", "standard", "jepa")


def sentence(r, key):
    x = r.get(key)
    if not isinstance(x, str) or not 0 < len(x.strip()) <= 300:
        raise ValueError(tx("Scrivi una frase, al massimo 300 caratteri.", "Write a sentence, at most 300 characters."))
    return " ".join(x.split())


def twins(r):
    """How the two language models were trained and what was measured on sentences they had never seen."""
    m = language()
    return measures() | {"params": m.n_params, "extra": int(sum(v.size for k, v in m.twins["jepa"].items() if k != "scale"))}


def write(r):
    """One token at a time: the twins say a sentence in other words, or the original model carries on a text."""
    m, heat, free = language(), integer(r, "heat", 0, 0, 20) / 10, r.get("free") is True
    text = sentence(r, "sentence")
    for kind in KINDS[:1] if free else KINDS[1:]:
        rng, ids = np.random.default_rng(integer(r, "seed", 0, 0, 10 ** 6)), []
        for t, p, top in m.write(text if free else text + "\n", kind, heat, rng):
            ids.append(t)
            yield {"kind": kind, "token": m.tok.decode([t]), "end": t == END, "p": p, "text": m.tok.decode(ids), "top": [[m.tok.decode([i]) if i != END else None, q] for i, q in top]}


def alike(r):
    """How close are two texts for each model, and how unusual is that closeness among sentences about different things?"""
    m, a, b = language(), sentence(r, "a"), sentence(r, "b")
    out = {}
    for kind in KINDS:
        x, y = m.embed(a, kind), m.embed(b, kind)
        out[kind] = {how: {"near": near(x, y, how), **measures()["models"][kind][how]} for how in ("jepa", "last", "mean")}
    return out


def views(r):
    """Ten pairs of sentences, all against all: do those with the same meaning end up closer?"""
    m, rng, all_ = language(), np.random.default_rng(integer(r, "seed", 0, 0, 10 ** 6)), measures()["examples"]
    how = r.get("how", "jepa")
    if how not in ("jepa", "last", "mean"):
        raise ValueError(tx("Dati non validi: ", "Invalid data: ") + "how")
    pick, out = [all_[i] for i in rng.permutation(len(all_))[:10]], {}
    for kind in KINDS:
        a, b = ([m.embed(x[j], kind) for x in pick] for j in (0, 1))
        out[kind] = [[round(near(x, y, how), 4) for y in b] for x in a]
    return {"pairs": pick, "near": out}


def worlds():
    text = {"name": "text", "ready": weights.ready("text"), "repo": weights.FILES["text"][0], "mb": weights.FILES["text"][3], "params": 134.5}
    return {"worlds": [{"name": n, "ready": weights.ready(n), "repo": weights.FILES[n][0], "mb": weights.FILES[n][3],
                        "size": w.size, "start": w.start, "goal": w.goal, "params": {"fourroom": 21.7, "djepa": 36.4}.get(n, 18.0),
                        "doors": list(getattr(w, "doors", [])), "half": getattr(w, "half", 0)} for n, w in SCENES.items()] + [text], "max_moves": MAX_MOVES}


def download(r):
    if r.get("world") not in weights.FILES:
        raise ValueError(tx("Mondo sconosciuto", "Unknown world"))
    for done in weights.download(r["world"]):
        yield {"done": done}


ACTIONS = {f.__name__: f for f in (analyze, encoder, action, whatif, latent, surprise, energy, architecture, hierarchy, familiar, decide, twins, alike, views)}
STREAMS = {"plan": plan, "live": live, "contest": contest, "write": write, "download": download}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _allowed(self):
        """Only this page may use the server: blocks other sites open in the browser."""
        local = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
        o = self.headers.get("Origin")
        return self.headers.get("Host") in local and (o is None or o.split("://")[-1] in local)

    def _send(self, body, kind="application/json", status=200):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._allowed():
            return self._send({"error": "origin not allowed"}, status=403)
        file = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css")}.get(self.path)
        if file:
            return self._send((WEB / file[0]).read_bytes(), file[1])
        if self.path == "/api/worlds":
            return self._send(worlds())
        self._send({"error": "not found"}, status=404)

    def do_POST(self):
        LANG.set("en" if self.headers.get("X-Lang") == "en" else "it")
        np.seterr(all="ignore")  # applies per thread: silences harmless warnings from BLAS
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if not self._allowed() or "application/json" not in self.headers.get("Content-Type", ""):
            return self._send({"error": tx("origine non ammessa", "origin not allowed")}, status=403)
        name = self.path.removeprefix("/api/")
        try:
            r = json.loads(body or b"{}")
            if not isinstance(r, dict):
                raise ValueError(tx("JSON non valido", "invalid JSON"))
            if name in STREAMS:
                return self._stream(STREAMS[name](r))
            if name not in ACTIONS:
                return self._send({"error": tx("non trovato", "not found")}, status=404)
            self._send(ACTIONS[name](r))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            if not isinstance(e, ValueError):
                import traceback
                traceback.print_exc()
            self._send({"error": str(e) or type(e).__name__}, status=400)

    def _stream(self, events):
        """One JSON per line, as soon as it is ready."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            try:
                for e in events:
                    self.wfile.write(json.dumps(e, ensure_ascii=False).encode() + b"\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                raise
            except Exception as e:
                self.wfile.write(json.dumps({"error": str(e) or type(e).__name__}).encode() + b"\n")
        except (BrokenPipeError, ConnectionResetError):
            events.close()  # the user pressed Stop


def open_window(url):
    """Dedicated fixed-size Chrome window; without Chrome, a tab in the default browser."""
    size = os.environ.get("WINDOW", "1440x900")
    # the page applies the size: if Chrome is already open, --window-size is ignored
    if sys.platform != "darwin" or subprocess.run(["open", "-na", "Google Chrome", "--args", f"--app={url}/#window={size}"],
                                                  capture_output=True).returncode:
        webbrowser.open(url)


if __name__ == "__main__":
    ThreadingHTTPServer.daemon_threads = True
    ThreadingHTTPServer.allow_reuse_address = os.name != "nt"  # on Windows it would let two copies share the port
    try:
        s = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        retry = "set PORT=8431 && start.bat" if os.name == "nt" else "PORT=8431 ./start.command"
        sys.exit(f"Port {PORT} is in use: JEPA Anatomy may already be open. Otherwise: {retry}")
    print(f"JEPA Anatomy at http://127.0.0.1:{PORT}  (Ctrl+C to quit)")
    if "--no-browser" not in sys.argv:
        threading.Timer(.6, open_window, [f"http://127.0.0.1:{PORT}"]).start()
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        print("\nClosed.")
