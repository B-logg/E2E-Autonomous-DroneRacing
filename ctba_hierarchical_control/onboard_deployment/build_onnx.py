#!/usr/bin/env python3
"""policy_weights.npz -> policy_step.onnx (for TensorRT / onnxruntime on the Jetson), checked
against selftest.npz on the way.  Needs torch + onnx (+ onnxruntime for the last check);
no JAX.  Run on a laptop, then copy the bundle.

    python3 onboard_deployment/build_onnx.py --bundle deploy_bundle

One ONNX call = one 10 ms control step (batch 1):
    inputs   mask (1,64,64,1) float {0,255} | vec (1,32) float [acc, att, flight_plan, rates]
             deter (1,D) | stoch (1,S*C) | prev_action (1,4) | is_first (1,1) {0,1}
             gumbel (1,S,C): sampling noise for the latent (all zeros = most likely class)
    outputs  action (1,4) | deter_out | stoch_out | p_g (1,3) decoded gate-frame position, m
Feed deter_out / stoch_out / action back as deter / stoch / prev_action on the next step.

On the Jetson (FP32 recommended: the memory is recurrent, FP16 drift accumulates):
    trtexec --onnx=policy_step.onnx --saveEngine=policy_step_fp32.engine
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
EPS = 1e-4


def rms(x, scale):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * scale


def symexp(x):
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)      # ONNX has no expm1


class PolicyStep(nn.Module):
    def __init__(self, w: dict, meta: dict):
        super().__init__()
        d = meta["dims"]
        self.D, self.S, self.C, self.G = d["deter"], d["stoch"], d["classes"], d["blocks"]
        self.unimix = float(d["unimix"])
        self.n_cnn, self.n_enc, self.n_pol, self.n_dec = len(d["mults"]), d["enc_layers"], d["pol_layers"], d["dec_layers"]
        self.enc_symlog, self.dec_symlog = meta["enc_symlog"], meta["dec_symlog"]
        self.p = nn.ParameterDict()
        for k, v in w.items():
            t = torch.from_numpy(np.asarray(v, np.float32))
            if k.startswith("enc/cnn") and k.endswith("/kernel"):
                t = t.permute(3, 2, 0, 1).contiguous()          # HWIO -> OIHW
            self.p[k.replace("/", "|")] = nn.Parameter(t, requires_grad=False)

    def _w(self, k):
        return self.p[k.replace("/", "|")]

    def lin(self, x, n):
        return x @ self._w(f"{n}/kernel") + self._w(f"{n}/bias")

    def dense(self, x, n, norm):
        return F.silu(rms(self.lin(x, n), self._w(f"{norm}/scale")))

    def block(self, x, n):
        k = self._w(f"{n}/kernel")                              # (g, in/g, out/g)
        g = k.shape[0]
        y = torch.einsum("bki,kio->bko", x.reshape(x.shape[0], g, -1), k)
        return y.reshape(x.shape[0], -1) + self._w(f"{n}/bias")

    def forward(self, mask, vec, deter, stoch, prev_action, is_first, gumbel):
        keep = 1.0 - is_first
        deter, stoch, prev_action = deter * keep, stoch * keep, prev_action * keep
        b = vec.shape[0]
        # encoder
        v = torch.sign(vec) * torch.log1p(torch.abs(vec)) if self.enc_symlog else vec
        for i in range(self.n_enc):
            v = self.dense(v, f"enc/mlp{i}", f"enc/mlp{i}norm")
        x = (mask / 255.0 - 0.5).permute(0, 3, 1, 2)            # NHWC -> NCHW
        for i in range(self.n_cnn):
            x = F.conv2d(x, self._w(f"enc/cnn{i}/kernel"), self._w(f"enc/cnn{i}/bias"), padding="same")
            x = F.max_pool2d(x, 2)
            x = x.permute(0, 2, 3, 1)                           # norm over channels, NHWC
            x = F.silu(rms(x, self._w(f"enc/cnn{i}norm/scale")))
            x = x.permute(0, 3, 1, 2)
        img = x.permute(0, 2, 3, 1).reshape(b, -1)              # flatten H, W, C like JAX
        tokens = torch.cat([v, img], -1)
        # RSSM core
        a = prev_action / torch.clamp(torch.abs(prev_action), min=1.0)
        x0 = self.dense(deter, "dyn/dynin0", "dyn/dynin0norm")
        x1 = self.dense(stoch, "dyn/dynin1", "dyn/dynin1norm")
        x2 = self.dense(a, "dyn/dynin2", "dyn/dynin2norm")
        g = self.G
        h = torch.cat([x0, x1, x2], -1)
        h = torch.cat([deter.reshape(b, g, -1), h[:, None, :].expand(b, g, h.shape[-1])], -1).reshape(b, -1)
        h = F.silu(rms(self.block(h, "dyn/dynhid0"), self._w("dyn/dynhid0norm/scale")))
        r, c, u = torch.chunk(self.block(h, "dyn/dyngru").reshape(b, g, -1), 3, -1)
        r, c, u = r.reshape(b, -1), c.reshape(b, -1), u.reshape(b, -1)
        cand = torch.tanh(torch.sigmoid(r) * c)
        upd = torch.sigmoid(u - 1.0)
        deter = upd * cand + (1.0 - upd) * deter
        # posterior + sample (Gumbel-max on the unimix probabilities, as JAX's categorical)
        x = self.dense(torch.cat([deter, tokens], -1), "dyn/obs0", "dyn/obs0norm")
        logit = self.lin(x, "dyn/obslogit").reshape(b, self.S, self.C)
        prob = (1.0 - self.unimix) * torch.softmax(logit, -1) + self.unimix / self.C
        z = torch.log(prob) + gumbel
        onehot = (z >= z.max(-1, keepdim=True).values).float()
        stoch = onehot.reshape(b, -1)
        # actor
        x = torch.cat([deter, stoch], -1)
        for i in range(self.n_pol):
            x = self.dense(x, f"pol/mlp/linear{i}", f"pol/mlp/norm{i}")
        action = torch.tanh(self.lin(x, "pol/head/action/mean"))
        # decoder: gate-frame position only
        x = torch.cat([stoch, deter], -1)
        for i in range(self.n_dec):
            x = self.dense(x, f"dec/mlp/linear{i}", f"dec/mlp/norm{i}")
        p_g = self.lin(x, "dec/vec/info_p_g/pred")
        p_g = symexp(p_g) if self.dec_symlog else p_g
        return action, deter, stoch, p_g


def run_sequence(fn, st, D, SC):
    """Feed selftest inputs step by step through `fn` (numpy arrays in/out)."""
    deter = np.zeros((1, D), np.float32)
    stoch = np.zeros((1, SC), np.float32)
    act = np.zeros((1, 4), np.float32)
    outs = {"action": [], "deter": [], "p_g": [], "stoch": []}
    for t in range(len(st["action"])):
        a, deter, stoch, pg = fn(st["mask"][t][None, ..., None].astype(np.float32), st["vec"][t][None],
                                 deter, stoch, act, np.array([[float(st["is_first"][t])]], np.float32),
                                 st["gumbel"][t][None])
        act = a
        for k, v in (("action", a), ("deter", deter), ("p_g", pg), ("stoch", stoch)):
            outs[k].append(v[0])
    return {k: np.stack(v) for k, v in outs.items()}


def compare(name, got, st, log):
    da = np.abs(got["action"] - st["action"]).max()
    dd = np.abs(got["deter"] - st["deter"]).max()
    dp = np.abs(got["p_g"] - st["p_g"]).max()
    ds = (got["stoch"] != st["stoch"]).any(-1).mean()
    ok = da < 2e-3 and dp < 2e-2 and ds < 0.02
    log(f"  {name:<22} vs numpy selftest ({len(st['action'])} steps): action max {da:.2e}, memory max {dd:.2e}, "
        f"p_g max {dp:.2e}, latent differs on {100 * ds:.1f}% of steps -> {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=pathlib.Path, required=True)
    args = ap.parse_args()
    b = args.bundle
    meta = json.loads((b / "policy_meta.json").read_text())
    with np.load(b / "policy_weights.npz") as z:
        w = {k.replace("|", "/"): z[k] for k in z.files}
    st = dict(np.load(b / "selftest.npz"))
    D = meta["dims"]["deter"]
    SC = meta["dims"]["stoch"] * meta["dims"]["classes"]
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    model = PolicyStep(w, meta).eval()

    def torch_fn(*xs):
        with torch.no_grad():
            return [y.numpy() for y in model(*[torch.from_numpy(np.ascontiguousarray(x)) for x in xs])]

    ok = compare("torch", run_sequence(torch_fn, st, D, SC), st, log)

    ex = (torch.zeros(1, 64, 64, 1), torch.zeros(1, sum(meta["enc_vec_dims"])), torch.zeros(1, D),
          torch.zeros(1, SC), torch.zeros(1, 4), torch.ones(1, 1),
          torch.zeros(1, meta["dims"]["stoch"], meta["dims"]["classes"]))
    path = b / "policy_step.onnx"
    torch.onnx.export(model, ex, path, opset_version=17, dynamo=False,
                      input_names=["mask", "vec", "deter", "stoch", "prev_action", "is_first", "gumbel"],
                      output_names=["action", "deter_out", "stoch_out", "p_g"])
    log(f"  wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
    try:
        import onnxruntime as ort
    except ImportError:
        log("  onnxruntime not installed: ONNX file not checked here (run_example.py --selftest checks it)")
    else:
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        names = [i.name for i in sess.get_inputs()]
        ort_fn = lambda *xs: sess.run(None, dict(zip(names, xs)))  # noqa: E731
        ok &= compare("onnxruntime (CPU)", run_sequence(ort_fn, st, D, SC), st, log)
    (b / "onnx_report.txt").write_text("\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
