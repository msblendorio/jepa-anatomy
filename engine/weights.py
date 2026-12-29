"""Reads a PyTorch weights.pt file without PyTorch.

The file is a zip: data.pkl describes the tensors, data/N holds their numbers. A pickle can run
arbitrary code when opened, so here only the names a weights file needs are accepted. H-JEPA is saved as
whole PyTorch objects: their classes become empty shells, which hold the tensors and run nothing.
"""
import collections, hashlib, os, pickle, urllib.request, zipfile
import numpy as np

HOME = os.environ.get("JEPA_MODELS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
FILES = {  # world -> (Hugging Face repository, commit, file, MB, SHA-256)
    "pusht": ("quentinll/lewm-pusht", "22b330c28c27ead4bfd1888615af1340e3fe9052", "weights.pt", 72.3,
              "48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607"),
    "tworooms": ("quentinll/lewm-tworooms", "77adaae0bc31deab21c93740d1f8bb947cd0bdec", "weights.pt", 72.3,
                 "566f223624ea4bfb39dbfe6ae731198dd6ea73b7b8919fed6b1ecafca810f7dd"),
    "fourroom": ("jepa-world-models/h-jepa", "08fc8a21208671a87741f2960aeba9b5db4420e0", "fourroom/fourroom_hjepa_l3/seed42/fourroom_hjepa_l3_object.ckpt", 87.1,
                 "d40d9f06279c4840e92330923dee437e7742df86bffb985285abf78f2f315163"),
    "djepa": ("Shuaijun/D-JEPA", "be170e07d9de744e20b54cb6512c9d54cec44939", "pusht-exact-realization-full/model.pt", 145.8,
              "983be0921f3b1d393ce9c6b0e6acfda8272b546ec7009e93ec0a4466a91a1ba2"),
    "text": ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2", "model.safetensors", 269.1,
             "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"),
}
TOKENIZER = ("tokenizer.json", "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c")  # the language model needs this too
SHELLS = ("torch.nn.", "torch._C._nn", "transformers.", "models.", "numpy", "_codecs")
DTYPES = {"FloatStorage": np.dtype("<f4"), "LongStorage": np.dtype("<i8")}


def path(world, name="weights.pt"):
    return os.path.join(HOME, world, name)


def ready(world):
    return os.path.exists(path(world)) and (world != "text" or os.path.exists(path(world, TOKENIZER[0])))


def download(world):
    """Yields the fraction downloaded; a file appears in its place only once complete and verified."""
    repo, commit, file, mb, sha = FILES[world]
    if world == "text":  # small: first, without counting it
        for _ in _fetch(repo, commit, TOKENIZER[0], 2, TOKENIZER[1], path(world, TOKENIZER[0])):
            pass
    yield from _fetch(repo, commit, file, mb, sha, path(world))


def _fetch(repo, commit, file, mb, sha, target):
    os.makedirs(os.path.dirname(target), exist_ok=True)
    part, h, done = f"{target}.{os.getpid()}.part", hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/{commit}/{file}", timeout=60) as r, open(part, "wb") as f:
            total = int(r.headers.get("Content-Length") or mb * 1e6)
            while piece := r.read(1 << 20):
                f.write(piece)
                h.update(piece)
                done += len(piece)
                yield done / total
        if h.hexdigest() != sha:
            raise ValueError("The downloaded file does not match the published one: try again.")
        os.replace(part, target)
    finally:
        if os.path.exists(part):
            os.remove(part)


class Shell:
    """Stands for a class of the file: keeps its contents, runs none of its code."""
    def __new__(cls, *a, **k):
        return object.__new__(cls)

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)

    def tensors(self, prefix=""):
        d = self.__dict__
        out = {prefix + k: v for k, v in {**d.get("_parameters", {}), **d.get("_buffers", {})}.items() if v is not None}
        for k, v in d.get("_modules", {}).items():
            out |= v.tensors(f"{prefix}{k}.") if v is not None else {}
        return out


class _Reader(pickle.Unpickler):
    def __init__(self, z, root):
        super().__init__(z.open(f"{root}/data.pkl"))
        self.z, self.root = z, root

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return self._tensor
        if (module, name) == ("torch._utils", "_rebuild_parameter"):
            return lambda data, *_: data
        if (module, name) in (("__builtin__", "set"), ("builtins", "set")):
            return set
        if module == "torch" and name in DTYPES:
            return DTYPES[name]
        if module.startswith(SHELLS):
            return type(name, (Shell,), {})
        raise pickle.UnpicklingError(f"{module}.{name} is not allowed in a weights file")

    def persistent_load(self, pid):
        _, dtype, key, _, _ = pid
        return np.frombuffer(self.z.read(f"{self.root}/data/{key}"), dtype)

    @staticmethod
    def _tensor(data, offset, shape, stride, *_):
        steps = [s * data.itemsize for s in stride]
        return np.lib.stride_tricks.as_strided(data[offset:], shape, steps).copy()


def read(file):
    with zipfile.ZipFile(file) as z:
        root = next(n for n in z.namelist() if n.endswith("/data.pkl")).rsplit("/", 1)[0]
        content = _Reader(z, root).load()
        return content.tensors() if isinstance(content, Shell) else dict(content)
