"""After training: python train/collect.py RUNS DATA. Puts the first seed's twins in the app, whatever their score.
RUNS holds original.json, standard_1, jepa_1, standard_2... as written by train/llm_jepa.py; DATA as there."""
import json, os, shutil, sys
import numpy as np
from llm_jepa import split
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine")

runs, data = sys.argv[1:3]
read = lambda name: json.load(open(f"{runs}/{name}.json"))
found = {k: [read(f"{k}_{s}") for s in (1, 2, 3)] for k in ("standard", "jepa")}
for k in found:
    shutil.copy(f"{runs}/{k}_1.npz", os.path.join(HERE, f"text_{k}.npz"))
_, _, test = split(data)
out = {"models": {"original": read("original"), **{k: v[0] for k, v in found.items()}}, "runs": found, "groups": len(test),
       "examples": [g[:2] for g in test[:200]]}
with open(os.path.join(HERE, "text_results.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=0)
