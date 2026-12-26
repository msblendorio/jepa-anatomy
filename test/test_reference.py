"""Compares the NumPy engine with PyTorch on the real weights. Needs torch and transformers."""
import os, sys
import numpy as np, torch, torch.nn.functional as F
from transformers import ViTConfig, ViTModel
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from engine import weights
from engine.hjepa import HJEPA, renamed
from engine.lewm import LeWM, MEAN, STD, epps_pulley
from engine.worlds import WORLDS

rng = np.random.default_rng(0)


def reference(w, frames, actions, H=16):
    w = {k: torch.tensor(v) for k, v in w.items()}
    lin = lambda n, x: F.linear(x, w[n + ".weight"], w.get(n + ".bias"))
    ln = lambda n, x: F.layer_norm(x, (192,), w[n + ".weight"], w[n + ".bias"])

    def mlp(n, x):
        h = F.batch_norm(lin(n + ".net.0", x), *(w[f"{n}.net.1.{s}"] for s in ("running_mean", "running_var", "weight", "bias")))
        return lin(n + ".net.3", F.gelu(h))
    vit = ViTModel(ViTConfig(hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768,
                             image_size=224, patch_size=14), add_pooling_layer=False).eval()
    ours = {k[8:]: v for k, v in w.items() if k.startswith("encoder.")}
    names = set(vit.state_dict())
    if not set(ours) <= names:  # newer transformers renamed the layers
        table = (("encoder.layer.", "layers."), ("attention.attention.query", "attention.q_proj"), ("attention.attention.key", "attention.k_proj"),
                 ("attention.attention.value", "attention.v_proj"), ("attention.output.dense", "attention.o_proj"),
                 ("intermediate.dense", "mlp.fc1"), ("output.dense", "mlp.fc2"))
        for a, b in table:
            ours = {k.replace(a, b): v for k, v in ours.items()}
    vit.load_state_dict(ours, strict=True)
    x = (torch.tensor(frames).float() / 255 - torch.tensor(MEAN)) / torch.tensor(STD)
    z = mlp("projector", vit(x.permute(0, 3, 1, 2)).last_hidden_state[:, 0])
    a = F.conv1d(torch.tensor(actions).permute(0, 2, 1), w["action_encoder.patch_embed.weight"], w["action_encoder.patch_embed.bias"]).permute(0, 2, 1)
    c = lin("action_encoder.embed.2", F.silu(lin("action_encoder.embed.0", a)))
    return z.numpy(), predictor(w, z[None], c, H).numpy()


def predictor(w, z, c, H):
    lin = lambda n, x: F.linear(x, w[n + ".weight"], w.get(n + ".bias"))
    ln = lambda n, x: F.layer_norm(x, (192,), w[n + ".weight"], w[n + ".bias"])
    h = z + w["predictor.pos_embedding"][:, :z.shape[1]]
    for i in range(sum(k.endswith("attn.to_qkv.weight") for k in w)):
        n = f"predictor.transformer.layers.{i}."
        s1, k1, g1, s2, k2, g2 = lin(n + "adaLN_modulation.1", F.silu(c)).chunk(6, -1)
        y = ln(n + "attn.norm", F.layer_norm(h, (192,), eps=1e-6) * (1 + k1) + s1)
        q, k, v = (t.view(1, -1, H, 64).transpose(1, 2) for t in lin(n + "attn.to_qkv", y).chunk(3, -1))
        h = h + g1 * lin(n + "attn.to_out.0", F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(1, -1, H * 64))
        y = ln(n + "mlp.net.0", F.layer_norm(h, (192,), eps=1e-6) * (1 + k2) + s2)
        h = h + g2 * lin(n + "mlp.net.4", F.gelu(lin(n + "mlp.net.1", y)))
    h = F.batch_norm(lin("pred_proj.net.0", ln("predictor.transformer.norm", h)[0]), *(w[f"pred_proj.net.1.{s}"] for s in ("running_mean", "running_var", "weight", "bias")))
    return lin("pred_proj.net.3", F.gelu(h))


def upper(w, z, c):
    """One upper level of H-JEPA: state from below, action summed up from two actions below, prediction."""
    w = {k: torch.tensor(v) for k, v in w.items()}
    lin = lambda n, x: F.linear(x, w[n + ".weight"], w[n + ".bias"])
    z = F.layer_norm(torch.tensor(z), (192,), w["encoder.encoder.input_norm.weight"], w["encoder.encoder.input_norm.bias"])
    z = lin("encoder.encoder.fc2", F.gelu(lin("encoder.encoder.fc1", z)))
    pool = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(64, 2, 128, 0, batch_first=True, norm_first=True), 1, enable_nested_tensor=False).eval()
    pool.load_state_dict({k[13:]: v for k, v in w.items() if k.startswith("pool.encoder.")}, strict=True)
    x = lin("pool.step_mlp.fc1", torch.tensor(c)) + w["pool.pos"][1:3]
    x = F.gelu(lin("pool.head.0", pool(torch.cat([w["pool.pos"][:1].expand(len(c), 1, 64), x], 1))[:, 0]))
    x = lin("pool.head.3", F.layer_norm(x, (64,), w["pool.head.2.weight"], w["pool.head.2.bias"]))
    a = F.layer_norm(x, (4,), w["pool.final_ln.weight"], w["pool.final_ln.bias"], 1e-6)
    return z, a, predictor(w, z[None], lin("action_encoder.embed.2", F.silu(lin("action_encoder.embed.0", a)))[None], 8)


for world in weights.FILES:
    w = weights.read(weights.path(world))
    frames = np.array([WORLDS[world](WORLDS[world].random(rng)).frame() for _ in range(3)])
    actions = rng.standard_normal((1, 3, 10)).astype(np.float32)
    m = HJEPA(w) if world == "fourroom" else LeWM(w)
    with torch.no_grad():
        z, p = reference(renamed(w, 1) if world == "fourroom" else w, frames, actions, m.pred_heads)
    z2 = m.encode(frames)
    p2 = m.predict(z2[None], m.embed_action(actions))[0]
    print(world, "largest difference: state", abs(z - z2).max(), "prediction", abs(p - p2).max())
    assert abs(z - z2).max() < 1e-4 and abs(p - p2).max() < 1e-4
    for n, u in enumerate(getattr(m, "levels", [])[1:], 2):
        below, c = m.lift(z2, 1, n - 1), rng.standard_normal((3, 2, 192)).astype(np.float32)
        with torch.no_grad():
            ref = upper(renamed(w, n), below, c)
        ours = [u.encode(below), u.sum_up(c)]
        ours.append(u.predict(ours[0][None], u.embed_action(ours[1][None]))[0])
        gaps = [abs(a.numpy() - b).max() for a, b in zip(ref, ours)]
        print("  level", n, "largest difference: state, action, prediction", gaps)
        assert max(gaps) < 1e-4

# SIGReg: the original integrates with torch, same knots and weights
x = rng.standard_normal((128, 7)).astype(np.float32) * 1.3
t = torch.linspace(0, 3, 17)
xt, phi = torch.tensor(x)[..., None] * t, torch.exp(-t ** 2 / 2)
ref = 2 * torch.trapezoid(((xt.cos().mean(0) - phi) ** 2 + xt.sin().mean(0) ** 2) * phi, t) * 128
assert np.allclose(ref.numpy(), epps_pulley(x), rtol=1e-4)
print("OK")
