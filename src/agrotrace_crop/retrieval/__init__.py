"""MST-Net Pro inference and prediction-head adaptation on CPU.

Inputs are reflectance fractions in ascending wavelength order. Only numerical
arrays are loaded from checkpoints. Optional full training lives in training.py.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import erf, softmax

BANDS = (450, 560, 650, 730, 840)
SEEDS = (3407, 3408, 3409)
MODELS = ("joint", "zhejiang", "hebei", "chongqing")
WEIGHTS = Path(__file__).resolve().parent / "weights"


def _features(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 5 or len(x) == 0:
        raise ValueError("Expected a nonempty n x 5 array in 450, 560, 650, 730, 840 nm order.")
    if not np.all(np.isfinite(x)) or np.any((x < 0) | (x > 1)):
        raise ValueError("Reflectance must be finite and expressed as fractions in [0, 1].")
    return x


@lru_cache(maxsize=15)
def _checkpoint(model, seed):
    if model not in (*MODELS, "pretrained") or seed not in SEEDS:
        raise ValueError(f"Unknown checkpoint {model!r} or seed {seed!r}.")
    with np.load(WEIGHTS / f"{model}_{seed}.npz", allow_pickle=False) as data:
        state = dict(data)
    for v in state.values():
        v.setflags(write=False)
    return state


def load_state(model="joint", seed=3407):
    """Return a shallow copy of the state dictionary with read-only arrays."""
    return dict(_checkpoint(model, seed))


def simulation():
    """Return the five-band PROSAIL training spectra and their simulated LAI."""
    with np.load(WEIGHTS / "simulation.npz", allow_pickle=False) as f:
        return f["x"], f["y"]


def spectral_coverage(reference, target):
    """Compare marginal ranges and nearest-reference distances in reference SD units."""
    from scipy.spatial import cKDTree
    r, x = _features(reference), _features(target)
    sd = r.std(0)
    if np.any(sd < 1e-10):
        raise ValueError("Reference must vary in all five bands.")
    dist = cKDTree(r / sd).query(x / sd)[0]
    inside = ((x >= r.min(0)) & (x <= r.max(0))).all(1)
    return dict(reference_n=len(r), target_n=len(x), inside_fraction=float(inside.mean()),
                median_distance=float(np.median(dist)), p95_distance=float(np.quantile(dist, 0.95)))


def _gelu(x):
    return 0.5 * x * (1 + erf(x * 0.7071067811865476))


def _affine(x, w, name):
    y = x @ w[name + ".weight"].T
    b = w.get(name + ".bias")
    return y if b is None else y + b


def _bn(x, w, name):
    return ((x - w[name + ".running_mean"]) / np.sqrt(w[name + ".running_var"] + 1e-5)
            * w[name + ".weight"] + w[name + ".bias"])


def _norm(x, w, name):
    d = x - x.mean(-1, keepdims=True)
    return (d / np.sqrt((d*d).mean(-1, keepdims=True) + 1e-5)
            * w[name + ".weight"] + w[name + ".bias"])


def _conv(x, w, name):
    # Channels last in activations, (out, in, kernel) in saved filters.
    weight = w[name + ".weight"]
    if weight.shape[-1] == 1:
        y = x @ weight[:, :, 0].T
    else:
        pad = np.pad(x, ((0, 0), (1, 1), (0, 0)))
        view = np.lib.stride_tricks.sliding_window_view(pad, 3, axis=1)
        y = view.reshape(len(x)*x.shape[1], -1) @ weight.reshape(len(weight), -1).T
        y = y.reshape(len(x), x.shape[1], -1)
    return y + w[name + ".bias"]


def _residual(x, w, idx):
    name = f"cnn_encoder.{idx}."
    a = _gelu(_bn(_conv(x, w, name+"conv1"), w, name+"bn1"))
    b = _bn(_conv(a, w, name+"conv2"), w, name+"bn2")
    shortcut = _bn(_conv(x, w, name+"shortcut.0"), w, name+"shortcut.1")
    return _gelu(b + shortcut)


def _transformer(x, w, idx):
    key = f"trans_layers.{idx}."
    qkv = x @ w[key+"self_attn.in_proj_weight"].T + w[key+"self_attn.in_proj_bias"]
    q, k, v = qkv.reshape(len(x), 5, 3, 4, 32).transpose(2, 0, 3, 1, 4)
    att = softmax((q @ k.swapaxes(-1, -2)) * (32 ** -0.5), axis=-1)
    fused = (att @ v).transpose(0, 2, 1, 3).reshape(len(x), 5, 128)
    x = _norm(x + _affine(fused, w, key+"self_attn.out_proj"), w, key+"norm1")
    u = np.maximum(_affine(x, w, key+"linear1"), 0)
    return _norm(x + _affine(u, w, key+"linear2"), w, key+"norm2")


def encode(X, state):
    """Return standardized-input, pre-head features of shape (n, 256)."""
    w = state
    x = ((_features(X) - w["x_mean"]) / w["x_scale"]).astype(np.float32)[:, :, None]
    h = _residual(x, w, 0)
    t = _affine(x, w, "embedding_trans") + w["pos_embed"]
    pro = "bridge.weight" in w
    if pro:
        t = t + _affine(h, w, "bridge")
    for i in range(3):
        t = _transformer(t, w, i)
    att = softmax(_affine(t, w, "trans_pool.0"), axis=1)
    a = (t * att).sum(1)
    c = h
    for i in (2, 4):
        c = _residual(np.maximum(c[:, 0:4:2], c[:, 1:5:2]), w, i)
    c = c[:, 0]
    if pro:
        c += _affine(np.concatenate([(h*att).sum(1), t.mean(1)], 1), w, "skip")
        joint = np.concatenate([a, c], 1)
        g = np.tanh(_affine(_gelu(_affine(joint, w, "gate.0")), w, "gate.2"))
        a, c = a*(1+g), c*(1-g)
    return np.concatenate([a, c], 1)


def _head(features, w):
    x = _affine(features, w, "fusion_head.0")
    z = _bn(x, w, "fusion_head.1")
    u = _gelu(z)
    b = _affine(u, w, "fusion_head.4")
    v = _gelu(b)
    return _affine(v, w, "fusion_head.6"), (x, z, u, b, v)


def regress(features, state):
    """Apply one trained head and restore the physical LAI scale."""
    pred, _ = _head(features, state)
    return pred.reshape(-1) * state["y_scale"] + state["y_mean"]


def _states(model):
    if isinstance(model, str):
        if model not in MODELS:
            raise ValueError(f"model must be one of {MODELS} or fitted states.")
        return [load_state(model, s) for s in SEEDS]
    states = [model] if isinstance(model, dict) else list(model)
    if not states or any(not isinstance(s, dict) for s in states):
        raise ValueError("Provide a checkpoint label or at least one trained state.")
    return states


def predict_lai(X, model="joint", batch_size=512):
    """Mean LAI across three seeds or a supplied list of states, without clipping."""
    x = _features(X)
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    states = _states(model)
    result = np.zeros(len(x))
    for w in states:
        for i in range(0, len(x), batch_size):
            loc = slice(i, i+batch_size)
            result[loc] += regress(encode(x[loc], w), w) / len(states)
    return result


def _dgelu(x):
    return 0.5*(1 + erf(x*0.7071067811865476)) + x*np.exp(-0.5*x*x)*0.3989422804014327


def _head_grad(f, target, w):
    """Full-batch Smooth L1 gradient with frozen BN moments and no dropout."""
    pred, (x, z, u, b, v) = _head(f, w)
    delta = np.clip(pred-target, -1, 1) / len(f)
    grads = {}
    def linear(name, values, d):
        key = "fusion_head." + name
        grads[key+".weight"] = d.T @ values
        grads[key+".bias"] = d.sum(0)
        return d @ w[key+".weight"]
    d = linear("6", v, delta) * _dgelu(b)
    d = linear("4", u, d) * _dgelu(z)
    sd = np.sqrt(w["fusion_head.1.running_var"] + 1e-5)
    xnorm = (x - w["fusion_head.1.running_mean"]) / sd
    grads["fusion_head.1.weight"] = (d*xnorm).sum(0)
    grads["fusion_head.1.bias"] = d.sum(0)
    linear("0", f, d * w["fusion_head.1.weight"] / sd)
    return grads


def adapt_head(X, y, model="joint", epochs=50, lr=0.0003, weight_decay=0.001):
    """Fit a new LAI prediction head for each source state using the wheat S2 recipe.

    Supply calibration records only. Batch-normalization statistics stay fixed.
    Returned states are accepted by predict_lai and leave source files unchanged.
    """
    x = _features(X)
    y = np.asarray(y, dtype=float).ravel()
    if len(y) != len(x) or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Expected one finite, non-negative LAI per spectrum.")
    if epochs < 1 or lr <= 0 or weight_decay < 0 or not np.isfinite([lr, weight_decay]).all():
        raise ValueError("Use positive epochs and learning rate and non-negative weight decay.")
    out = []
    for source in _states(model):
        w = dict(source)
        f = encode(x, w)
        target = ((y[:, None]-w["y_mean"]) / w["y_scale"]).astype(np.float32)
        first, second = {}, {}
        for step in range(1, epochs+1):
            grads = _head_grad(f, target, w)
            for k, grad in grads.items():
                first[k] = 0.9 * first.get(k, 0.) + 0.1 * grad
                second[k] = 0.999 * second.get(k, 0.) + 0.001 * grad**2
                update = (first[k] / (1-0.9**step)) / (np.sqrt(second[k] / (1-0.999**step))+1e-8)
                w[k] = w[k] * (1-lr*weight_decay) - lr*update
        out.append(w)
    return tuple(out)

