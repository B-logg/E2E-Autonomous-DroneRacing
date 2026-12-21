#!/usr/bin/env python3
"""Everything that runs on the Jetson, in one file: GateNet -> policy -> RC sticks for Betaflight.

    camera frame (240x320 BGR, already downscaled by nvvidconv)
        -> GateNet (undistort onto gatenet_K, ONNX)          -> 64x64 mask {0,255}
    MSP_RAW_IMU + MSP_ATTITUDE (raw MSP values)              -> rates, acc, attitude (FRD)
    + flight plan (which gate is next; advanced from the policy's own decoded position)
        -> policy (ONNX on GPU; numpy fallback)              -> throttle, roll, pitch, yaw rate
        -> RC (roll, pitch, throttle, yaw) microseconds      -> MSP_SET_RAW_RC  (Betaflight ANGLE mode)

Needs numpy; GateNet also needs opencv + onnxruntime + pyyaml.  Nothing here ever stops
the policy or cuts the throttle: taking over is the safety pilot's RC switch.

    from onboard import Onboard
    ob = Onboard("bundle", gatenet_onnx="gatenet_240x320.onnx",
                 calibration="camera_calibration_imx219_1640x1232.yaml")
    camera thread, every frame:   ob.new_frame(frame_bgr_240x320)
    control loop, every 10 ms:    rc = ob.step(gyro_dps, acc_raw, roll_decideg, pitch_decideg)
                                  send MSP_SET_RAW_RC(*rc)
    ob.start()                    once, right before handing control to the policy
                                  (drone on the floor 1.8-2.0 m before G1, facing it, armed)
    ob.save_log()                 after landing

Checks (no hardware):  python3 onboard.py --bundle bundle --selftest [--policy auto|onnx|numpy]

The policy runs on policy_step.onnx through onnxruntime (TensorRT FP32 > CUDA > CPU) when the
bundle has it (onboard_deployment/build_onnx.py); the numpy Policy is the reference and the fallback.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import threading
import time

import numpy as np

# =============================================================================== MSP <-> policy
# Simulator / policy: FRD body axes, ZYX angles (roll right +, pitch nose-up +).
# Betaflight MSP_RAW_IMU board frame: x forward, y left, z up -> FRD = (x, -y, -z)
# (fitted on our flight logs: system_identification/results_angle_chain.json).  MSP_ATTITUDE pitch = -FRD pitch.
FLU_TO_FRD = np.array([1.0, -1.0, -1.0], np.float32)


def obs_from_msp(gyro_dps, acc_raw, roll_decideg, pitch_decideg):
    """Raw MSP -> (rates rad/s, acc g, (roll, pitch) rad), all FRD."""
    rates = np.radians(np.asarray(gyro_dps, np.float32)) * FLU_TO_FRD
    acc = np.asarray(acc_raw, np.float32) / 512.0 * FLU_TO_FRD          # 512 LSB per g
    att = np.radians(np.array([roll_decideg, -pitch_decideg], np.float32) / 10.0)
    return rates.astype(np.float32), acc.astype(np.float32), att.astype(np.float32)


def rc_from_action(a):
    """Policy action (throttle, roll, pitch, yaw rate) in [-1,1] -> RC us (roll, pitch, throttle, yaw).
    FC must have: ANGLE mode, angle_limit 55, full yaw stick = 229 deg/s, AETR channel map."""
    a = np.clip(np.asarray(a, np.float64), -1.0, 1.0)
    return (int(round(1500 + 500 * a[1])),            # roll: stick right = roll right
            int(round(1500 - 500 * a[2])),            # pitch: a2 > 0 = nose up = stick back
            int(round(1000 + 500 * (a[0] + 1.0))),    # throttle 0..1
            int(round(1500 + 500 * a[3])))            # yaw: stick right = nose right


# =============================================================================== the policy
def _silu(x):
    return x / (1.0 + np.exp(-x))


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _rms(x, s):
    return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + 1e-4) * s


def _symlog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def _symexp(x):
    return np.sign(x) * np.expm1(np.abs(x))


class Policy:
    """DreamerV3 policy step (encoder -> RSSM -> actor, + decoded gate position), float32 numpy.
    Same maths as Agent.policy(mode="eval"); export_policy.py proves it against JAX."""

    def __init__(self, bundle, seed=0):
        bundle = pathlib.Path(bundle)
        self.meta = json.loads((bundle / "policy_meta.json").read_text())
        with np.load(bundle / "policy_weights.npz") as z:
            self.w = {k.replace("|", "/"): z[k].astype(np.float32) for k in z.files}
        d = self.meta["dims"]
        self.D, self.S, self.C, self.G = d["deter"], d["stoch"], d["classes"], d["blocks"]
        self.unimix = d["unimix"]
        self.n_cnn, self.n_enc, self.n_pol, self.n_dec = len(d["mults"]), d["enc_layers"], d["pol_layers"], d["dec_layers"]
        self.vec_keys, self.vec_dims = self.meta["enc_vec_keys"], self.meta["enc_vec_dims"]
        self.rng = np.random.default_rng(seed)
        self._ck = [self.w[f"enc/cnn{i}/kernel"].reshape(-1, self.w[f"enc/cnn{i}/kernel"].shape[-1])
                    for i in range(self.n_cnn)]
        self.reset()

    def reset(self, batch=1):
        self.deter = np.zeros((batch, self.D), np.float32)
        self.stoch = np.zeros((batch, self.S * self.C), np.float32)
        self.prev = np.zeros((batch, 4), np.float32)
        self._tok = None

    def _lin(self, x, n):
        return x @ self.w[f"{n}/kernel"] + self.w[f"{n}/bias"]

    def _dense(self, x, n, norm):
        return _silu(_rms(self._lin(x, n), self.w[f"{norm}/scale"]))

    def _block(self, x, n):
        k = self.w[f"{n}/kernel"]
        y = np.einsum("bki,kio->bko", x.reshape(x.shape[0], k.shape[0], -1), k)
        return y.reshape(x.shape[0], -1) + self.w[f"{n}/bias"]

    def encode_mask(self, mask):
        x = np.asarray(mask, np.float32).reshape(-1, 64, 64, 1) / 255.0 - 0.5
        for i in range(self.n_cnn):
            kh, kw, _, cout = self.w[f"enc/cnn{i}/kernel"].shape
            b, h, w, c = x.shape
            xp = np.pad(x, ((0, 0), (kh // 2,) * 2, (kw // 2,) * 2, (0, 0)))
            cols = np.empty((b, h, w, kh, kw, c), np.float32)
            for dy in range(kh):
                for dx in range(kw):
                    cols[:, :, :, dy, dx, :] = xp[:, dy:dy + h, dx:dx + w, :]
            x = (cols.reshape(b * h * w, -1) @ self._ck[i] + self.w[f"enc/cnn{i}/bias"]).reshape(b, h, w, cout)
            x = x.reshape(b, h // 2, 2, w // 2, 2, cout).max((2, 4))
            x = _silu(_rms(x, self.w[f"enc/cnn{i}norm/scale"]))
        return x.reshape(x.shape[0], -1)

    def step(self, mask, vec, is_first, mask_id=None, gumbel=None):
        """mask (64,64) or (B,64,64) uint8; vec (32,) or (B,32) in meta["enc_vec_keys"] order
        (acc, att, flight_plan, rates).  Returns action (B,4) and decoded gate position p_g (B,3)."""
        vec = np.asarray(vec, np.float32).reshape(-1, sum(self.vec_dims))
        b = vec.shape[0]
        if self.deter.shape[0] != b:
            self.reset(b)
        keep = (~np.asarray(is_first, bool).reshape(-1))[:, None].astype(np.float32)
        deter, stoch, prev = self.deter * keep, self.stoch * keep, self.prev * keep
        # encoder (the CNN is skipped while the camera frame is the same)
        if mask_id is not None and self._tok is not None and self._tok[0] == mask_id:
            img = self._tok[1]
        else:
            img = self.encode_mask(mask)
            self._tok = (mask_id, img) if mask_id is not None else None
        v = _symlog(vec) if self.meta["enc_symlog"] else vec
        for i in range(self.n_enc):
            v = self._dense(v, f"enc/mlp{i}", f"enc/mlp{i}norm")
        tokens = np.concatenate([v, img], -1)
        # RSSM core (block GRU)
        a = prev / np.maximum(1.0, np.abs(prev))
        x = np.concatenate([self._dense(deter, "dyn/dynin0", "dyn/dynin0norm"),
                            self._dense(stoch, "dyn/dynin1", "dyn/dynin1norm"),
                            self._dense(a, "dyn/dynin2", "dyn/dynin2norm")], -1)
        x = np.concatenate([deter.reshape(b, self.G, -1), x[:, None, :].repeat(self.G, 1)], -1).reshape(b, -1)
        x = _silu(_rms(self._block(x, "dyn/dynhid0"), self.w["dyn/dynhid0norm/scale"]))
        r, c, u = np.split(self._block(x, "dyn/dyngru").reshape(b, self.G, -1), 3, -1)
        cand = np.tanh(_sig(r.reshape(b, -1)) * c.reshape(b, -1))
        upd = _sig(u.reshape(b, -1) - 1.0)
        deter = upd * cand + (1.0 - upd) * deter
        # posterior: sample the latent (as in training and evaluation)
        x = self._dense(np.concatenate([deter, tokens], -1), "dyn/obs0", "dyn/obs0norm")
        logit = self._lin(x, "dyn/obslogit").reshape(b, self.S, self.C)
        self.last_logit = logit
        p = np.exp(logit - logit.max(-1, keepdims=True))
        p = (1.0 - self.unimix) * p / p.sum(-1, keepdims=True) + self.unimix / self.C
        if gumbel is None:
            gumbel = -np.log(-np.log(self.rng.uniform(1e-9, 1.0 - 1e-9, p.shape)))
        idx = np.argmax(np.log(p) + gumbel, -1)
        stoch = np.zeros((b, self.S, self.C), np.float32)
        np.put_along_axis(stoch, idx[..., None], 1.0, -1)
        stoch = stoch.reshape(b, -1)
        # actor: deterministic action
        x = np.concatenate([deter, stoch], -1)
        for i in range(self.n_pol):
            x = self._dense(x, f"pol/mlp/linear{i}", f"pol/mlp/norm{i}")
        action = np.tanh(self._lin(x, "pol/head/action/mean"))
        # decoder: where the world model thinks the drone is, in the current gate's frame
        x = np.concatenate([stoch, deter], -1)
        for i in range(self.n_dec):
            x = self._dense(x, f"dec/mlp/linear{i}", f"dec/mlp/norm{i}")
        p_g = self._lin(x, "dec/vec/info_p_g/pred")
        p_g = _symexp(p_g) if self.meta["dec_symlog"] else p_g
        self.deter, self.stoch, self.prev = deter, stoch, action
        return action, p_g


class OnnxPolicy(Policy):
    """The same policy step through policy_step.onnx (build_onnx.py) on the Jetson's GPU:
    TensorRT FP32 if onnxruntime has it, else CUDA, else CPU.  Same interface and state as
    Policy (deter / stoch / prev live here and are fed back every step); the numpy Policy
    stays the reference for the selftest.  FP32 on purpose: the memory is recurrent."""

    def __init__(self, bundle, onnx_path=None, seed=0, cache_dir=None):
        import onnxruntime as ort
        bundle = pathlib.Path(bundle)
        self.meta = json.loads((bundle / "policy_meta.json").read_text())
        d = self.meta["dims"]
        self.D, self.S, self.C = d["deter"], d["stoch"], d["classes"]
        self.vec_keys, self.vec_dims = self.meta["enc_vec_keys"], self.meta["enc_vec_dims"]
        self.rng = np.random.default_rng(seed)
        onnx_path = pathlib.Path(onnx_path or bundle / "policy_step.onnx")
        cache = pathlib.Path(cache_dir or bundle / "trt_cache")
        cache.mkdir(parents=True, exist_ok=True)
        have = ort.get_available_providers()
        prov = []
        if "TensorrtExecutionProvider" in have:
            prov.append(("TensorrtExecutionProvider", {"trt_fp16_enable": False, "trt_engine_cache_enable": True,
                                                       "trt_engine_cache_path": str(cache)}))
        prov += [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in have]
        self.sess = ort.InferenceSession(str(onnx_path), providers=prov)
        self.provider = self.sess.get_providers()[0]
        self.reset()

    def reset(self, batch=1):
        assert batch == 1, "policy_step.onnx is batch 1"
        super().reset(1)

    def step(self, mask, vec, is_first, mask_id=None, gumbel=None):
        vec = np.asarray(vec, np.float32).reshape(1, -1)
        if gumbel is None:
            gumbel = -np.log(-np.log(self.rng.uniform(1e-9, 1.0 - 1e-9, (1, self.S, self.C))))
        feed = {"mask": np.asarray(mask, np.float32).reshape(1, 64, 64, 1), "vec": vec,
                "deter": self.deter, "stoch": self.stoch, "prev_action": self.prev,
                "is_first": np.array([[float(bool(np.ravel(is_first)[0]))]], np.float32),
                "gumbel": np.asarray(gumbel, np.float32).reshape(1, self.S, self.C)}
        action, self.deter, self.stoch, p_g = self.sess.run(["action", "deter_out", "stoch_out", "p_g"], feed)
        self.prev = action
        return action, p_g


def make_policy(bundle, backend="auto"):
    """backend: 'onnx' (GPU via onnxruntime), 'numpy', or 'auto' = onnx if policy_step.onnx and
    onnxruntime are there, else numpy (with a warning: numpy is CPU-only and can be too slow)."""
    if backend in ("onnx", "auto"):
        try:
            if (pathlib.Path(bundle) / "policy_step.onnx").exists():
                return OnnxPolicy(bundle)
            if backend == "onnx":
                raise FileNotFoundError(f"{bundle}/policy_step.onnx missing: onboard_deployment/build_onnx.py --bundle {bundle}")
        except ImportError:
            if backend == "onnx":
                raise
        print("warning: policy on numpy (CPU) -- check the step time with --selftest", flush=True)
    return Policy(bundle)


# =============================================================================== flight plan
class FlightPlan:
    """Which gate is next.  It is a policy INPUT (24 numbers of track geometry), not a pass/fail
    check: the index moves on when the decoded position along the gate normal x_g > -0.15 m
    (SkyDreamer II-H), re-arms once x_g < -0.5 m, at most once per 0.25 s."""

    def __init__(self, meta, pass_x=-0.15, rearm_x=-0.5, min_gap_s=0.25):
        self.table = np.asarray(meta["flight_plan"]["table"], np.float32)
        self.pass_x, self.rearm_x, self.min_gap = pass_x, rearm_x, min_gap_s
        self.reset()

    def reset(self):
        self.index, self.passed, self.armed, self.since = 0, 0, True, 1e9

    @property
    def vector(self):
        return self.table[self.index]

    def update(self, x_g, dt):
        self.since += dt
        if not self.armed and x_g < self.rearm_x:
            self.armed = True
        if self.armed and x_g > self.pass_x and self.since >= self.min_gap:
            self.index = (self.index + 1) % len(self.table)
            self.passed += 1
            self.armed, self.since = False, 0.0
            return True
        return False


# =============================================================================== GateNet
class GateNet:
    """240x320 BGR frame (from nvvidconv) -> undistort onto gatenet_K -> GateNet ONNX -> 64x64 {0,255}."""

    TARGET_K = np.array([[260.076, 0.0, 159.5], [0.0, 259.704, 119.5], [0.0, 0.0, 1.0]])

    def __init__(self, onnx_path, calibration_yaml):
        import cv2
        import onnxruntime as ort
        import yaml
        self.cv2 = cv2
        c = yaml.safe_load(open(calibration_yaml))
        c = c["camera"]["calibration"] if "camera" in c else c
        K = np.array(c["camera_matrix"]["data"], np.float64).reshape(3, 3)
        dist = np.array(c["distortion_coefficients"]["data"], np.float64)
        sx, sy = 320 / int(c["image_width"]), 240 / int(c["image_height"])
        Ks = K.copy()
        Ks[0, 0] *= sx
        Ks[1, 1] *= sy
        Ks[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
        Ks[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
        got = np.array([Ks[0, 0], Ks[1, 1], Ks[0, 2], Ks[1, 2]])
        if np.abs(got - [248.454, 249.148, 157.979, 120.835]).max() > 1e-2:
            raise ValueError(f"calibration yaml gives 320x240 K {got.round(3)}: wrong file?")
        self.m1, self.m2 = cv2.initUndistortRectifyMap(Ks, dist, None, self.TARGET_K, (320, 240), cv2.CV_16SC2)
        prov = [p for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
                if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(str(onnx_path), providers=prov)
        self.inp = self.sess.get_inputs()[0].name

    def __call__(self, frame_bgr):
        assert frame_bgr.shape[:2] == (240, 320), f"need the 240x320 nvvidconv frame, got {frame_bgr.shape}"
        img = self.cv2.remap(frame_bgr, self.m1, self.m2, self.cv2.INTER_LINEAR)
        x = self.cv2.cvtColor(img, self.cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        full = (np.asarray(self.sess.run(None, {self.inp: x})[0]).reshape(240, 320) > 0).astype(np.float32)
        small = self.cv2.resize(full, (64, 64), interpolation=self.cv2.INTER_AREA)
        return np.where(small >= 0.5, 255, 0).astype(np.uint8)


# =============================================================================== all together
class Onboard:
    def __init__(self, bundle, gatenet_onnx=None, calibration=None, log_dir="flight_logs", policy="auto"):
        self.policy = make_policy(bundle, policy)
        print(f"policy backend: {getattr(self.policy, 'provider', 'numpy (CPU)')}", flush=True)
        self.fp = FlightPlan(self.policy.meta)
        self.gatenet = GateNet(gatenet_onnx, calibration) if gatenet_onnx else None
        self.dt = 1.0 / self.policy.meta["control"]["freq_hz"]
        self.log_dir = pathlib.Path(log_dir)
        self._lock = threading.Lock()
        self.mask, self.mask_time, self.frame_id = None, 0.0, 0
        self.rows, self.first = [], True

    def new_frame(self, frame_bgr):
        """Camera thread: run GateNet on the newest frame and keep its mask for the control loop."""
        self.new_mask(self.gatenet(frame_bgr))

    def new_mask(self, mask64):
        """Use this instead of new_frame() if GateNet already runs elsewhere (64x64 uint8 {0,255})."""
        with self._lock:
            self.mask, self.mask_time = np.asarray(mask64, np.uint8), time.monotonic()
            self.frame_id += 1

    def start(self):
        """Fresh memory, flight plan at G1.  Call right before handing control to the policy."""
        self.policy.reset()
        self.fp.reset()
        self.first, self.rows, self.t0 = True, [], time.monotonic()

    def step(self, gyro_dps, acc_raw, roll_decideg, pitch_decideg):
        """Every 10 ms with the latest raw MSP values -> (roll, pitch, throttle, yaw) RC us."""
        t = time.monotonic()
        with self._lock:
            mask, mtime, fid = self.mask, self.mask_time, self.frame_id
        if mask is None:
            raise RuntimeError("no camera mask yet: start the camera/GateNet thread before the control loop")
        rates, acc, att = obs_from_msp(gyro_dps, acc_raw, roll_decideg, pitch_decideg)
        parts = {"rates": rates, "acc": acc, "att": att, "flight_plan": self.fp.vector}
        vec = np.concatenate([np.ravel(parts[k]) for k in self.policy.vec_keys]).astype(np.float32)
        action, p_g = self.policy.step(mask, vec, self.first, mask_id=fid)
        action, p_g = action[0], p_g[0]
        self.first = False
        passed = self.fp.update(float(p_g[0]), self.dt)
        rc = rc_from_action(action)
        self.rows.append([round(t - self.t0, 4), self.fp.index, int(passed), *np.round(p_g, 3),
                          *np.round(action, 4), *rc, *np.round(rates, 3), *np.round(acc, 3), *np.round(att, 4),
                          round((t - mtime) * 1e3, 1), round((time.monotonic() - t) * 1e3, 2)])
        return rc

    def save_log(self, name=None):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / (name or time.strftime("flight_%Y%m%d_%H%M%S.csv"))
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "gate_index", "passed", "xg", "yg", "zg", "a_thr", "a_roll", "a_pitch", "a_yaw",
                        "rc_roll", "rc_pitch", "rc_thr", "rc_yaw", "p", "q", "r", "ax", "ay", "az",
                        "roll", "pitch", "mask_age_ms", "step_ms"])
            w.writerows(self.rows)
        return path


# =============================================================================== checks
def selftest(bundle, backend="auto"):
    """Reproduce the exporter's numbers (selftest.npz) on this machine, and time a step."""
    st = dict(np.load(pathlib.Path(bundle) / "selftest.npz"))
    pol = make_policy(bundle, backend)
    print(f"policy backend: {getattr(pol, 'provider', 'numpy (CPU)')}")
    err, ms = 0.0, []
    for t in range(len(st["action"])):
        t0 = time.perf_counter()
        a, pg = pol.step(st["mask"][t], st["vec"][t], bool(st["is_first"][t]), gumbel=st["gumbel"][t][None])
        ms.append((time.perf_counter() - t0) * 1e3)
        err = max(err, float(np.abs(a[0] - st["action"][t]).max()))
    ok = err < 2e-3
    print(f"selftest: {len(ms)} steps, worst action error {err:.1e} -> {'PASS' if ok else 'FAIL'}")
    ms = np.array(ms[3:])
    print(f"step time with the CNN (new camera frame): median {np.median(ms):.2f} ms, p99 {np.percentile(ms, 99):.2f} ms")
    ob = Onboard(bundle, policy=backend)
    ob.new_mask(st["mask"][0])
    ob.start()
    ts = []
    for k in range(300):
        if k % 3 == 0:
            ob.new_mask(st["mask"][(k // 3) % len(st["mask"])])
        t0 = time.perf_counter()
        ob.step([0, 0, 0], [0, 0, 512], 0, 0)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts = np.array(ts[5:])
    print(f"100 Hz loop, new frame every 3rd step: median {np.median(ts):.2f} ms, p99 {np.percentile(ts, 99):.2f} ms "
          f"(budget 10 ms)")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--policy", default="auto", choices=["auto", "onnx", "numpy"])
    args = ap.parse_args()
    raise SystemExit(0 if selftest(args.bundle, args.policy) else 1)
