#!/bin/bash
# Trains the twins, measures them and puts them in the app. It uses the GPU for one to two hours.
# Stop it whenever you like (Ctrl+C): started again, it skips the runs already finished.
# PYTHON needs torch, transformers and peft. models/training must hold base/ (SmolLM2-135M), paraphrase_train.jsonl
# (from github.com/rbalestr-lab/llm-jepa) and sts_test.jsonl (from mteb/stsbenchmark-sts).
cd "$(dirname "$0")/.." || exit 1
D=models/training; mkdir -p $D/runs
one() { [ -f "$D/runs/$1.json" ] || "${PYTHON:-python3}" train/llm_jepa.py $D/paraphrase_train.jsonl $D/sts_test.jsonl $D/base "$D/runs/$@" || exit 1; }
one original --kind original
for s in 1 2 3; do for k in standard jepa; do one ${k}_$s --kind $k --seed $s --steps 500; done; done
"${PYTHON:-python3}" train/collect.py $D/runs $D/paraphrase_train.jsonl && echo "Done: the Text world is ready."
