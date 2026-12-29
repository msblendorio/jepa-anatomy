"""Trains the two twins of the Text world. Needs torch, transformers and peft; the app itself does not.

LLM-JEPA (Huang, LeCun, Balestriero, arXiv:2509.14252) is a way of training, and its authors published no weights.
So here a small public model, SmolLM2-135M, learns to say a sentence in other words twice: same data, same order,
same starting point. The only difference is the loss.

    standard   next-token prediction
    jepa       next-token prediction + lambda * (1 - cos(Pred(Enc(sentence)), Enc(paraphrase)))

As in the paper the predictor is the model itself: k extra [PRED] tokens after the sentence, and the state of the last
one is compared with the state at the end of the paraphrase, read on its own. Differences: a smaller model, LoRA, an
unused token of the vocabulary as [PRED], and no chat template.

    python train/llm_jepa.py DATA STS MODEL OUT --kind jepa --seed 1
DATA: paraphrase_train.jsonl of github.com/rbalestr-lab/llm-jepa. STS: a split of mteb/stsbenchmark-sts, pairs of
sentences whose similarity was scored by people; only for measuring.
"""
import argparse, json, os, random, time, zlib
import numpy as np, torch, torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

EOS, PRED = 0, 16  # <|endoftext|>, <empty_output>
READ = ("jepa", "last", "mean")  # three ways of getting one state out of a sentence


def split(file):
    """Sentences come in groups that describe the same photo. Whole groups are kept aside, so no test sentence has a relative in training."""
    pairs = [tuple(m["content"] for m in json.loads(x)["messages"][1:3]) for x in open(file)]
    up = {}

    def root(x):
        up.setdefault(x, x)
        while up[x] != x:
            up[x] = x = up[up[x]]
        return x
    for a, b in pairs:
        up[root(a)] = root(b)
    groups = {}
    for x in up:
        groups.setdefault(root(x), []).append(x)
    fives = sorted((sorted(g) for g in groups.values() if len(g) == 5), key=lambda g: zlib.crc32(g[0].encode()))
    valid, test = fives[:500], fives[500:1500]
    aside = {x for g in valid + test for x in g}
    return [p for p in pairs if p[0] not in aside], valid, test


def pad(rows, fill, device):
    n = -(-max(map(len, rows)) // 16) * 16  # few different shapes: the GPU prepares its programs once
    return torch.tensor([r + [fill] * (n - len(r)) for r in rows], device=device)  # causal: padding on the right changes nothing


@torch.no_grad()
def embed(body, tok, texts, device):
    """jepa: a sentence as it is seen by [PRED]. last: the state of its last token. mean: the average of all its states."""
    out = {k: [] for k in READ}
    for i in range(0, len(texts), 64):
        t = [tok(x).input_ids for x in texts[i:i + 64]]
        n = torch.tensor([len(x) for x in t], device=device)
        h = body(input_ids=pad(t, EOS, device), use_cache=False).last_hidden_state.float()
        row = torch.arange(len(t), device=device)
        mask = (torch.arange(h.shape[1], device=device)[None] < n[:, None])[..., None]
        p = [tok(x + "\n").input_ids + [PRED] for x in texts[i:i + 64]]
        g = body(input_ids=pad(p, EOS, device), use_cache=False).last_hidden_state.float()
        out["jepa"].append(g[row, torch.tensor([len(x) - 1 for x in p], device=device)].cpu())
        out["last"].append(h[row, n - 1].cpu())
        out["mean"].append(((h * mask).sum(1) / n[:, None]).cpu())
    return {k: F.normalize(torch.cat(v), dim=-1).numpy() for k, v in out.items()}


def similarity(a, b, read):
    """Two sentences, one number. With jepa each sentence predicts the state of the other, in both directions."""
    if read == "jepa":
        return ((a["jepa"] * b["last"]).sum(-1) + (b["jepa"] * a["last"]).sum(-1)) / 2
    return (a[read] * b[read]).sum(-1)


def rank(x):
    """Ranks, with equal values sharing the average one."""
    _, back, n = np.unique(x, return_inverse=True, return_counts=True)
    return (n.cumsum() - (n - 1) / 2)[back]


def measure(model, tok, groups, sts, device):
    model.eval()
    body, head = model.model, model.lm_head
    loss = n = 0
    with torch.no_grad():
        for i in range(0, len(groups), 64):
            b = [(tok(g[0] + "\n").input_ids, tok(g[1]).input_ids) for g in groups[i:i + 64]]
            x, y = pad([t + c + [EOS] for t, c in b], EOS, device), pad([[-100] * len(t) + c + [EOS] for t, c in b], -100, device)
            keep = y[:, 1:] != -100
            loss += F.cross_entropy(head(body(input_ids=x).last_hidden_state[:, :-1][keep]), y[:, 1:][keep], reduction="sum").item()
            n += int(keep.sum())
    a, b = (embed(body, tok, [g[j] for g in groups], device) for j in (0, 1))
    c, d = (embed(body, tok, [x[j] for x in sts], device) for j in ("sentence1", "sentence2"))
    out = {"perplexity": float(np.exp(loss / n))}
    m, same = len(groups), np.eye(len(groups), dtype=bool)
    for r in READ:
        near = (a["jepa"] @ b["last"].T + a["last"] @ b["jepa"].T) / 2 if r == "jepa" else a[r] @ b[r].T
        pos, neg = near[same], near[~same]
        order = rank(np.concatenate([pos, neg]))
        out[r] = {"same": float(pos.mean()), "other": float(neg.mean()),
                  "right": float((order[:m].sum() - m * (m + 1) / 2) / (m * len(neg))),  # how often two sentences about one photo beat two at random
                  "people": float(np.corrcoef(rank(similarity(c, d, r)), rank(np.array([x["score"] for x in sts])))[0, 1])}
    model.train()
    return out


def main():
    p = argparse.ArgumentParser()
    for a in ("data", "sts", "model", "out"):
        p.add_argument(a)
    p.add_argument("--kind", choices=("standard", "jepa", "original"), required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--valid", action="store_true", help="measure on the validation groups: for trying things out")
    o = p.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(o.seed), np.random.seed(o.seed), torch.manual_seed(o.seed)
    tok = AutoTokenizer.from_pretrained(o.model)
    train, valid, test = split(o.data)
    sts = [json.loads(x) for x in open(o.sts)]
    model = AutoModelForCausalLM.from_pretrained(o.model, dtype=torch.float32).to(device)
    t0 = time.time()
    if o.kind != "original":
        random.shuffle(train)
        lora = get_peft_model(model, LoraConfig(r=o.rank, lora_alpha=2 * o.rank, target_modules="all-linear", bias="none"))
        params = [x for x in lora.parameters() if x.requires_grad]
        opt = torch.optim.AdamW(params, lr=o.lr, weight_decay=0.01)
        plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 50) * max(0.0, 1 - s / o.steps))
        for step in range(o.steps):
            b = [(tok(x + "\n").input_ids, tok(y).input_ids) for x, y in train[step * o.batch:(step + 1) * o.batch]]
            x = pad([t + c + [EOS] for t, c in b], EOS, device)
            y = pad([[-100] * len(t) + c + [EOS] for t, c in b], -100, device)
            with torch.autocast(device, torch.bfloat16):
                h = model.model(input_ids=x, use_cache=False).last_hidden_state.float()
            keep = y[:, 1:] != -100
            loss = ce = F.cross_entropy(model.lm_head(h[:, :-1][keep]), y[:, 1:][keep])
            if o.kind == "jepa":
                views = [t + [PRED] * o.k for t, _ in b] + [c for _, c in b]
                with torch.autocast(device, torch.bfloat16):
                    s = model.model(input_ids=pad(views, EOS, device), use_cache=False).last_hidden_state.float()
                s = s[torch.arange(len(views)), torch.tensor([len(v) - 1 for v in views])]
                cos = F.cosine_similarity(s[:len(b)], s[len(b):]).mean()
                loss = ce + o.lam * (1 - cos)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            plan.step()
            if step % 100 == 99:
                print(f"{step + 1}/{o.steps} next token {ce.item():.4f}" + (f" cosine {cos.item():.4f}" if o.kind == "jepa" else "") + f" {time.time() - t0:.0f}s", flush=True)
        out = {}
        for k, v in lora.state_dict().items():
            if "lora_" in k:  # 3.self_attn.q_proj.A
                out[k.split("model.layers.")[-1].replace(".lora_A.default.weight", ".A").replace(".lora_B.default.weight", ".B")] = v.cpu().numpy().astype(np.float16)
        np.savez(o.out + ".npz", scale=np.float32(2), **out)
    result = measure(model, tok, valid if o.valid else test, sts, device)
    print("RESULT", o.kind, o.seed, o.lam, round(time.time() - t0), json.dumps(result), flush=True)
    json.dump(result, open(o.out + ".json", "w"))


if __name__ == "__main__":
    main()
