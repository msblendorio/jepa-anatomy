"""Reads a PyTorch weights.pt file without PyTorch.

The file is a zip: data.pkl describes the tensors, data/N holds their numbers. A pickle can run
arbitrary code when opened, so here only the four names a weights file needs are accepted.
"""
import collections, hashlib, os, pickle, urllib.request, zipfile
import numpy as np

HOME = os.environ.get("JEPA_MODELS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
SIZE = 72.3  # MB, both files
FILES = {  # world -> (Hugging Face repository, commit, SHA-256 of weights.pt)
    "pusht": ("quentinll/lewm-pusht", "22b330c28c27ead4bfd1888615af1340e3fe9052",
              "48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607"),
    "tworooms": ("quentinll/lewm-tworooms", "77adaae0bc31deab21c93740d1f8bb947cd0bdec",
                 "566f223624ea4bfb39dbfe6ae731198dd6ea73b7b8919fed6b1ecafca810f7dd"),
}
DTYPES = {"FloatStorage": np.dtype("<f4"), "LongStorage": np.dtype("<i8")}


def path(world):
    return os.path.join(HOME, world, "weights.pt")


def download(world):
    """Yields the fraction downloaded; the file appears in its place only once complete and verified."""
    repo, commit, sha = FILES[world]
    target = path(world)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    part, h, done = f"{target}.{os.getpid()}.part", hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/{commit}/weights.pt", timeout=60) as r, open(part, "wb") as f:
            total = int(r.headers.get("Content-Length") or SIZE * 1e6)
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


class _Reader(pickle.Unpickler):
    def __init__(self, z, root):
        super().__init__(z.open(f"{root}/data.pkl"))
        self.z, self.root = z, root

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return self._tensor
        if module == "torch" and name in DTYPES:
            return DTYPES[name]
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
        return dict(_Reader(z, root).load())
