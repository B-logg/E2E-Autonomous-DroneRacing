"""StochGAN v4 generator forward in numpy: the same operations as handoff_v4/reference_forward.py
(reviewed; re-typed here so nothing is imported from the received folder)."""
import json
import numpy as np

EPS = 1e-5


def pad(x, p, mode):
    if isinstance(p, int):
        p = (p, p)
    return np.pad(x, ((0, 0), p, p, (0, 0)), mode=mode)


def conv2d(x, w, b, stride=1):
    kh, kw, cin, cout = w.shape
    n, h, ww, c = x.shape
    ho, wo = (h - kh) // stride + 1, (ww - kw) // stride + 1
    out = np.zeros((n, ho, wo, cout), np.float32)
    for i in range(kh):
        for j in range(kw):
            out += x[:, i:i + ho * stride:stride, j:j + wo * stride:stride, :] @ w[i, j]
    return out + b


def conv_transpose2(x, w, b):
    n, h, ww, c = x.shape
    z = np.zeros((n, 2 * h - 1, 2 * ww - 1, c), np.float32)
    z[:, ::2, ::2] = x
    return conv2d(pad(z, (1, 2), "constant"), w, b)


def inorm(x):
    mu = x.mean(axis=(1, 2), keepdims=True)
    var = x.var(axis=(1, 2), keepdims=True)
    return (x - mu) / np.sqrt(var + EPS)


class Generator:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.p = {k: z[k].astype(np.float32) for k in z.files if not k.startswith("_")}
        self.meta = json.loads(str(z["_meta"])) if "_meta" in z.files else {}
        self.nb = int(self.meta.get("n_blocks", 6))

    def k(self, n):
        return self.p[f"{n}/kernel"], self.p[f"{n}/bias"]

    def __call__(self, x):
        r = lambda v: np.maximum(v, 0.0)
        h = r(inorm(conv2d(pad(x, 3, "reflect"), *self.k("c7s1_32"))))
        h = r(inorm(conv2d(pad(h, 1, "constant"), *self.k("d64"), stride=2)))
        h = r(inorm(conv2d(pad(h, 1, "constant"), *self.k("d128"), stride=2)))
        for i in range(self.nb):
            t = r(inorm(conv2d(pad(h, 1, "reflect"), *self.k(f"R{i}/conv1"))))
            h = h + inorm(conv2d(pad(t, 1, "reflect"), *self.k(f"R{i}/conv2")))
        h = r(inorm(conv_transpose2(h, *self.k("u64"))))
        h = r(inorm(conv_transpose2(h, *self.k("u32"))))
        return np.tanh(conv2d(pad(h, 3, "reflect"), *self.k("c7s1_1")))


def translate(G, masks01, rng, batch=128):
    """masks (N,64,64) {0,1} -> G output (N,64,64) {0,1}, fresh U[-1,1] noise per frame."""
    out = np.empty(masks01.shape, np.uint8)
    for s in range(0, len(masks01), batch):
        m = masks01[s:s + batch].astype(np.float32)
        z = rng.uniform(-1, 1, m.shape).astype(np.float32)
        y = G(np.stack([2 * m - 1, z], -1))[..., 0]
        out[s:s + batch] = ((y + 1) * 0.5 > 0.5)
    return out
