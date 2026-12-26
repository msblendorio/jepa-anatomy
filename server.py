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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from engine import weights
from engine.lewm import LeWM, cem, distance, epps_pulley, sigreg
from engine.readout import Readout
from engine.worlds import BLOCK, WORLDS, denormalize, normalize, pygame

PORT = int(os.environ.get("PORT", 8430))
WEB = Path(__file__).parent / "web"
MAX_MOVES = 8
LAMBDA = 0.09  # weight of SIGReg in the published training configuration
LANG = ContextVar("lang", default="it")


def tx(it, en):
    return en if LANG.get() == "en" else it


def png(frame):
    f = io.BytesIO()
    pygame.image.save(pygame.image.frombuffer(frame.tobytes(), frame.shape[1::-1], "RGB"), f, "frame.png")
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()


def rounded(a, d=4):
    return np.round(np.asarray(a, np.float64), d).tolist()


class Lab:
    """A world with its trained model."""
    loaded, lock = {}, threading.Lock()

    def __init__(self, name):
        self.world = WORLDS[name]
        self.model = LeWM(weights.read(weights.path(name)))
        self.readout = Readout(self.world)

    @classmethod
    def of(cls, r):
        name = r.get("world")
        if name not in WORLDS:
            raise ValueError(tx("Mondo sconosciuto", "Unknown world"))
        with cls.lock:
            if name not in cls.loaded:
                if not os.path.exists(weights.path(name)):
                    raise ValueError(tx("Modello non ancora scaricato", "Model not downloaded yet"))
                cls.loaded[name] = cls(name)
        return cls.loaded[name]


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
    """What the action does: the same past, sixteen different directions."""
    lab = Lab.of(r)
    state, points = scene(lab, r)
    if not points:
        raise ValueError(tx("Aggiungi almeno una mossa sulla scena.", "Add at least one move on the scene."))
    t = integer(r, "step", 0, 0, len(points) - 1)
    states, frames, moves = simulate(lab, state, points)
    m, H = lab.model, lab.model.history
    z, a, past = m.encode(frames[:t + 1]), normalize(lab.world, moves), slice(max(0, t + 1 - H), t + 1)
    force = 1.0 if lab.world.name == "tworooms" else .2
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
    trace = []
    c = m.embed_action(a[None, past])
    m.predict(z[None, past], c, trace)
    size = lambda v: float(np.linalg.norm(v[0, -1]))
    return {"at": rounded(states[t]), "frame": png(frames[t]), "real": rounded(real), "guess": rounded(lab.readout(guess)),
            "read": rounded(lab.readout(m.encode(np.array(seen)))),
            "moves": rounded(moves[t]), "inputs": rounded(a[t], 3), "embedding": rounded(c[0, -1], 3),
            "layers": [{"att": size(x["att"]), "mlp": size(x["mlp"]), "attention": rounded(x["attention"][0, :, -1])} for x in trace]}


def latent(r):
    """The map of the latent space, and what SIGReg sees."""
    lab = Lab.of(r)
    states, frames, moves = simulate(lab, *scene(lab, r))
    z = lab.model.encode(frames)
    a = normalize(lab.world, moves)
    dream = lab.model.rollout(z[None, :1], a[None])[0]
    s = lab.readout.z[:len(lab.readout.states)]
    center = s.mean(0)
    _, sv, axes = np.linalg.svd(s - center, full_matrices=False)
    on_map = lambda v: rounded((v - center) @ axes[:2].T, 3)
    seed = integer(r, "seed", 0, 0, 10 ** 6)
    ways = np.random.default_rng(seed).standard_normal((lab.model.dim, 3)).astype(np.float32)
    ways /= np.linalg.norm(ways, axis=0)
    batch = s[:128]  # the batch size used in training
    error = float(((one_step(lab, z, a) - z[1:]) ** 2).mean()) if len(a) else None
    collapse = []
    for k in np.linspace(0, 1, 21):
        collapse.append([float(k), None if error is None else error * (1 - k) ** 2, sigreg(batch * np.float32(1 - k))])
    ideal = np.random.default_rng(1).standard_normal(batch.shape).astype(np.float32)
    return {"map": on_map(s), "states": rounded(lab.readout.states, 2), "path": on_map(z), "dream": on_map(dream),
            "share": rounded(sv ** 2 / (sv ** 2).sum()), "collapse": collapse, "ideal": sigreg(ideal), "lambda": LAMBDA,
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
    i = 2 if r.get("what") == "block" and lab.world.name == "pusht" else 0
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


def architecture(r):
    m = Lab.of(r).model
    count = lambda *names: int(sum(v.size for k, v in m.w.items() if k.startswith(names) and "running_" not in k))
    return {"dim": m.dim, "patch": m.patch, "history": m.history, "enc_layers": m.enc_layers, "enc_heads": m.enc_heads, "pred_layers": m.pred_layers,
            "pred_heads": m.pred_heads, "params": {"encoder": count("encoder.", "projector."), "action": count("action_encoder."),
                                                   "predictor": count("predictor.", "pred_proj."), "total": m.n_params}}


def worlds():
    return {"worlds": [{"name": n, "ready": os.path.exists(weights.path(n)), "repo": weights.FILES[n][0], "mb": weights.SIZE,
                        "size": w.size, "start": w.start, "goal": w.goal} for n, w in WORLDS.items()], "max_moves": MAX_MOVES}


def download(r):
    if r.get("world") not in weights.FILES:
        raise ValueError(tx("Mondo sconosciuto", "Unknown world"))
    for done in weights.download(r["world"]):
        yield {"done": done}


ACTIONS = {f.__name__: f for f in (analyze, encoder, action, latent, surprise, energy, architecture)}
STREAMS = {"plan": plan, "download": download}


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
