"""A small language model in NumPy: SmolLM2-135M, plus two sets of corrections (LoRA) learned with and without JEPA.

    words --tokenize--> tokens --30 layers--> a state of 576 numbers per token --> probability of every next token

The twins share the 135 million weights, published by Hugging Face; train/llm_jepa.py taught each one its corrections.
test/test_reference.py compares the results with the transformers library.
"""
import json, os, re
import numpy as np
from .lewm import silu, softmax

HERE = os.path.dirname(os.path.abspath(__file__))
END, PRED = 0, 16  # end of text; the unused token that plays [PRED]: "now predict the other view"
LAYERS, HEADS, SHARED, WIDTH = 30, 9, 3, 64  # each key and value serves three heads
PIECES = re.compile(r"'(?:s|t|re|ve|m|ll|d)| ?[^\W\d_]+|\d| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")


class Tokenizer:
    """Byte-level BPE, as in GPT-2, with every digit on its own."""
    def __init__(self, file):
        with open(file, encoding="utf-8") as f:
            m = json.load(f)["model"]
        self.ids = m["vocab"]
        self.names = {i: t for t, i in self.ids.items()}
        self.order = {tuple(x.split(" ") if isinstance(x, str) else x): i for i, x in enumerate(m["merges"])}
        plain = [*range(33, 127), *range(161, 173), *range(174, 256)]  # the other bytes borrow a printable character
        rest = [b for b in range(256) if b not in plain]
        self.char = {b: chr(b) for b in plain} | {b: chr(256 + i) for i, b in enumerate(rest)}
        self.byte = {c: b for b, c in self.char.items()}

    def encode(self, text):
        out = []
        for piece in PIECES.findall(text):
            t = [self.char[b] for b in piece.encode()]
            while len(t) > 1:  # join the pair learned first, again and again
                i = min(range(len(t) - 1), key=lambda i: self.order.get((t[i], t[i + 1]), 1 << 30))
                if (t[i], t[i + 1]) not in self.order:
                    break
                t[i:i + 2] = [t[i] + t[i + 1]]
            out += [self.ids[x] for x in t]
        return out

    def decode(self, ids):
        return bytes(self.byte[c] for i in ids if i > PRED for c in self.names[i]).decode("utf-8", "replace")


def read(file):
    """Reads a .safetensors file: a JSON index, then the numbers. BF16 is a float32 without its lower half."""
    with open(file, "rb") as f:
        raw = f.read()
    n = int.from_bytes(raw[:8], "little")
    out = {}
    for k, v in json.loads(raw[8:8 + n]).items():
        if k != "__metadata__":
            if v["dtype"] != "BF16":
                raise ValueError("unexpected number format: " + v["dtype"])
            a, b = v["data_offsets"]
            out[k] = (np.frombuffer(raw[8 + n + a:8 + n + b], "<u2").astype(np.uint32) << 16).view(np.float32).reshape(v["shape"])
    return out


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + np.float32(1e-5)) * w


class Text:
    def __init__(self, weights, tokenizer, twins=None):
        self.w, self.tok = weights, tokenizer
        self.table = weights["model.embed_tokens.weight"]
        self.twins = twins or {}
        self.n_params = sum(v.size for v in weights.values())

    @classmethod
    def load(cls, weights, tokenizer):
        twins = {}
        for name in ("standard", "jepa"):
            with np.load(os.path.join(HERE, f"text_{name}.npz")) as f:
                twins[name] = {k: f[k].astype(np.float32) for k in f.files}
        return cls(read(weights), Tokenizer(tokenizer), twins)

    def linear(self, name, x, fix):
        y = x @ self.w[f"model.layers.{name}.weight"].T
        return y + (x @ fix[name + ".A"].T) @ fix[name + ".B"].T * fix["scale"] if fix else y

    def states(self, ids, twin=None, cache=None):
        """Tokens -> (T,576), the state after each one. cache: a list, kept from one call to the next, with what was already read."""
        fix, x = self.twins.get(twin), self.table[ids]
        cache = [] if cache is None else cache
        past, T = cache[0][0].shape[1] if cache else 0, len(ids)
        angle = np.arange(past, past + T)[:, None] / 100000 ** (np.arange(0, WIDTH, 2) / WIDTH)
        cos, sin = (np.tile(f(angle), 2).astype(np.float32) for f in (np.cos, np.sin))
        turn = lambda v: v * cos + np.concatenate([-v[..., WIDTH // 2:], v[..., :WIDTH // 2]], -1) * sin  # the position, as a rotation
        future = np.triu(np.full((T, past + T), -np.inf, np.float32), past + 1)
        split = lambda v: v.reshape(T, -1, WIDTH).transpose(1, 0, 2)
        for i in range(LAYERS):
            h = rms(x, self.w[f"model.layers.{i}.input_layernorm.weight"])
            q, k, v = (split(self.linear(f"{i}.self_attn.{s}_proj", h, fix)) for s in "qkv")
            q, k = turn(q), turn(k)
            if past:
                k, v = np.concatenate([cache[i][0], k], 1), np.concatenate([cache[i][1], v], 1)
                cache[i] = k, v
            else:
                cache.append((k, v))
            k, v = (np.repeat(t, HEADS // SHARED, 0) for t in (k, v))
            a = softmax(q @ k.transpose(0, 2, 1) * np.float32(WIDTH ** -.5) + future)
            x = x + self.linear(f"{i}.self_attn.o_proj", (a @ v).transpose(1, 0, 2).reshape(T, -1), fix)
            h = rms(x, self.w[f"model.layers.{i}.post_attention_layernorm.weight"])
            x = x + self.linear(f"{i}.mlp.down_proj", silu(self.linear(f"{i}.mlp.gate_proj", h, fix)) * self.linear(f"{i}.mlp.up_proj", h, fix), fix)
        return rms(x, self.w["model.norm.weight"])

    def write(self, text, twin=None, heat=0, rng=None, most=40):
        """One token at a time. Yields (token chosen, its probability, the five most likely with theirs)."""
        ids, cache = self.tok.encode(text), []
        for _ in range(most):
            score = self.states(ids, twin, cache)[-1] @ self.table.T
            p = softmax(score)
            top = np.argsort(-p)[:5]
            t = int(top[0])
            if heat:
                q = softmax(score.astype(np.float64) / heat)
                t = int(rng.choice(len(q), p=q / q.sum()))
            yield t, float(p[t]), [(int(i), float(p[i])) for i in top]
            if t == END:
                return
            ids = [t]

    def embed(self, text, twin=None):
        """A sentence in 576 numbers, in three ways. jepa: after [PRED], what the other view should be like.
        last: the state of its last token. mean: the average of all its states."""
        h, unit = self.states(self.tok.encode(text), twin), lambda v: v / np.linalg.norm(v)
        return {"jepa": unit(self.states(self.tok.encode(text + "\n") + [PRED], twin)[-1]), "last": unit(h[-1]), "mean": unit(h.mean(0))}


def near(a, b, how):
    """Similarity of two sentences, 1 = same direction. With jepa each one predicts the state of the other, in both directions."""
    return float((a["jepa"] @ b["last"] + b["jepa"] @ a["last"]) / 2 if how == "jepa" else a[how] @ b[how])
