#!/usr/bin/env python3
"""Checkpoint -> deployment bundle for the drone, and the proof that the bundle is the
same policy.  Runs where JAX + DreamerV3 run (the skydreamer venv; a laptop CPU is fine).

    ../.venv/bin/python onboard_deployment/export_policy.py --snapshot <run>/snapshots/step_000008000000 \
        --out deploy_bundle [--closed-loop 50] [--laps 1]

<snapshot> is any folder with `config.yaml` and `ckpt/` (snapshot_ckpt.py / milestone_snapshots.py
make them; a run folder itself works too).

Writes to --out:
    policy_weights.npz   encoder, RSSM, actor, decoder weights (float32)
    policy_meta.json     sizes, input order, flight-plan table, control constants, source step
    selftest.npz         200 steps of inputs + onboard.py's outputs (fixed noise) for the
                         Jetson to reproduce (onboard.py --selftest, build_onnx.py)
    export_report.txt    what was checked and the numbers

Checks (all printed, all in the report):
  1. teacher-forced: the JAX agent flies the simulator; at every step the numpy port is given
     JAX's own memory and must produce the same next memory, action and decoded gate position
     (bfloat16 vs float32: differences ~1e-2 are expected, a wrong layer gives ~1).
  2. closed loop (--closed-loop N): the numpy port flies N simulated flights on its own, with
     the deployment flight-plan logic (index advanced from the decoded gate position, not by
     the simulator), and is scored like evaluate.py.  Compare with the JAX evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import pickle
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent            # ctba_hierarchical_control/onboard_deployment
HC = HERE.parent                                          # ctba_hierarchical_control
SKYDREAMER = pathlib.Path(os.environ.get("SKYDREAMER", HC.parent / "direct_motor_control")).expanduser()
sys.path.insert(0, str(SKYDREAMER / "third_party" / "dreamerv3"))
sys.path.insert(0, str(SKYDREAMER))
sys.path.insert(0, str(HC))
sys.path.insert(0, str(HERE))

from onboard import FlightPlan, Policy  # noqa: E402  (the exact code the drone runs)

_FP = FlightPlan.__init__.__defaults__          # (pass_x, rearm_x, min_gap_s)

KEEP = ("enc/", "dyn/dynin", "dyn/dynhid", "dyn/dyngru", "dyn/obs", "dec/mlp/", "dec/vec/", "pol/")


def flatten(tree, prefix=""):
    out = {}
    for k, v in tree.items():
        key = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out


def load_params(snapshot: pathlib.Path):
    ckroot = snapshot / "ckpt"
    folder = ckroot / (ckroot / "latest").read_text().strip()
    with open(folder / "agent.pkl", "rb") as f:
        agent = pickle.load(f)
    params = flatten(agent["params"])
    step = int(pickle.loads((folder / "step.pkl").read_bytes()))
    return params, step, folder


def make_meta(cfg, params, step, folder, track_name):
    import jax
    from ctba import env as E, params as P, tasks
    from ctba import camera as CAM
    from skydreamer import track as trk

    a = cfg["agent"]
    rssm, enc, dec, pol = a["dyn"]["rssm"], a["enc"]["simple"], a["dec"]["simple"], a["policy"]
    vec_keys = sorted(k for k in E.OBS_DIMS if not k.startswith("info_"))
    vec_dims = [E.OBS_DIMS[k] for k in vec_keys]
    assert params["enc/mlp0/kernel"].shape[0] == sum(vec_dims), (params["enc/mlp0/kernel"].shape, vec_dims)
    dec_keys = sorted({k.split("/")[2] for k in params if k.startswith("dec/vec/")})
    ccfg = tasks.make_config(f"ce_{track_name}")
    tr = ccfg.base.track
    with jax.transfer_guard("allow"), jax.default_device(jax.devices("cpu")[0]):
        table = np.stack([np.asarray(trk.flight_plan(tr, i)) for i in range(tr.n_gates)])
        pos, yaw = np.asarray(tr.pos), np.asarray(tr.yaw)
        inner, outer = np.asarray(tr.inner), np.asarray(tr.outer)
    launch = list(ccfg.base.launch)
    return {
        "source": {"step": step, "checkpoint": str(folder), "track": track_name,
                   "exported": time.strftime("%Y-%m-%d %H:%M:%S")},
        "dims": {"deter": rssm["deter"], "hidden": rssm["hidden"], "stoch": rssm["stoch"],
                 "classes": rssm["classes"], "blocks": rssm["blocks"], "unimix": rssm["unimix"],
                 "mults": list(enc["mults"]), "depth": enc["depth"], "kernel": enc["kernel"],
                 "units": enc["units"], "enc_layers": enc["layers"], "dec_layers": dec["layers"],
                 "pol_layers": pol["layers"], "image": [64, 64, 1]},
        "enc_vec_keys": vec_keys, "enc_vec_dims": vec_dims, "enc_symlog": bool(enc["symlog"]),
        "dec_keys": dec_keys, "dec_symlog": bool(dec["symlog"]),
        "flight_plan": {"table": table.round(6).tolist(), "start_index": 0,
                        "pass_x": _FP[0], "rearm_x": _FP[1], "min_gap_s": _FP[2]},
        "control": {"freq_hz": P.CONTROL_FREQ, "action_delay_steps": list(P.ACTION_DELAY),
                    "image_delay_steps": list(P.IMAGE_DELAY),
                    "angle_limit_deg": float(np.degrees(P.ANGLE_LIMIT)),
                    "yaw_rate_max_dps": float(np.degrees(P.YAW_RATE_MAX)),
                    "action": ["throttle", "roll", "pitch", "yaw_rate"]},
        "camera": {"name": ccfg.camera.name, "hfov_deg": ccfg.camera.hfov_deg, "vfov_deg": ccfg.camera.vfov_deg,
                   "tilt_deg": ccfg.camera.tilt_nominal if hasattr(ccfg.camera, "tilt_nominal") else None,
                   "gatenet_K_opencv": [float(x) for x in np.asarray(CAM.gatenet_K_opencv()).ravel()],
                   "mask": "64x64 uint8 {0,255}, row 0 = top of the image, GateNet on the undistorted 240x320"},
        "track": {"gate_pos_ned": pos.round(4).tolist(), "gate_yaw_rad": yaw.round(5).tolist(),
                  "inner_m": inner.round(3).tolist(), "outer_m": outer.round(3).tolist(),
                  "launch_before_G1_m": launch[:2], "launch_lateral_half_m": launch[2],
                  "launch_yaw_half_deg": launch[3]},
    }


def build_agent(snapshot: pathlib.Path, env):
    import elements
    import jax
    import ruamel.yaml as yaml
    from dreamerv3.agent import Agent
    from dreamerv3.main import wrap_env

    cfg = elements.Config(yaml.YAML(typ="safe").load((snapshot / "config.yaml").read_text()))
    upd = {"agent": {"decode_in_policy": True}, "jax": {"prealloc": False}}
    try:
        jax.devices("gpu")
    except RuntimeError:
        upd["jax"]["platform"] = "cpu"
    cfg = cfg.update(upd)
    wrapped = wrap_env(env, cfg)
    obs_space = {k: v for k, v in wrapped.obs_space.items() if not k.startswith("log/")}
    act_space = {k: v for k, v in wrapped.act_space.items() if k != "reset"}
    agent = Agent(obs_space, act_space, elements.Config(
        **cfg.agent, logdir=str(snapshot), seed=cfg.seed, jax=cfg.jax, batch_size=cfg.batch_size,
        batch_length=cfg.batch_length, replay_context=cfg.replay_context,
        report_length=cfg.report_length, replica=cfg.replica, replicas=cfg.replicas))
    cp = elements.Checkpoint(str(snapshot / "ckpt"))
    cp.agent = agent
    cp.load(keys=["agent"])
    return agent, cfg


def unpack(packed):
    """(B, 64, 8, 1) bit-packed -> (B, 64, 64) uint8 {0,255}."""
    bits = np.unpackbits(np.asarray(packed, np.uint8)[..., 0], axis=-1)
    return (bits * 255).astype(np.uint8)


def to_f32(x):
    return np.asarray(x, np.float32)


def teacher_forced(agent, pol: Policy, ccfg, episodes, steps, seed, log):
    import jax
    import jax.numpy as jnp
    from ctba import env as E

    reset_b, step_b = E.batched(ccfg)
    errs = {k: [] for k in ("deter", "action", "p_g", "argmax_agree", "p_sampled", "p_expected")}
    with jax.transfer_guard("allow"):
        st, obs = reset_b(jax.random.split(jax.random.key(seed), episodes))
        carry = agent.init_policy(episodes)
        first = np.ones(episodes, bool)
        alive = np.ones(episodes, bool)
        for t in range(steps):
            o = {k: (np.asarray(v).astype(np.uint8) if k == "mask" else to_f32(v))
                 for k, v in obs.items() if not k.startswith("log/")}
            o.update(reward=np.zeros(episodes, np.float32), is_first=first.copy(),
                     is_last=np.zeros(episodes, bool), is_terminal=np.zeros(episodes, bool))
            dyn0, act0 = carry[1], carry[3]
            d0 = to_f32(dyn0["deter"]); s0 = to_f32(dyn0["stoch"]).reshape(episodes, -1)
            a0 = to_f32(act0["action"])
            carry, act, out = agent.policy(carry, o, mode="eval")
            d1 = to_f32(carry[1]["deter"]); s1 = to_f32(carry[1]["stoch"]).reshape(episodes, -1)
            a1 = to_f32(act["action"])
            pg = to_f32(out["recon_info_p_g"])

            # give the port JAX's memory, and force JAX's sampled latent through the noise input
            pol.deter, pol.stoch, pol.prev = d0, s0, a0
            pol._tok = None
            chosen = s1.reshape(episodes, pol.S, pol.C).argmax(-1)
            force = np.zeros((episodes, pol.S, pol.C), np.float32)
            np.put_along_axis(force, chosen[..., None], 1e6, -1)
            vec = np.concatenate([o[k].reshape(episodes, -1) for k in pol.vec_keys], -1)
            an, pgn = pol.step(unpack(o["mask"]), vec, first, gumbel=force)
            dn, logit = pol.deter, pol.last_logit
            lp = logit - logit.max(-1, keepdims=True)
            prob = np.exp(lp) / np.exp(lp).sum(-1, keepdims=True)
            p_ch = np.take_along_axis(prob, chosen[..., None], -1)[..., 0]
            m = alive
            if m.any():
                errs["deter"].append(np.abs(dn - d1)[m].max(-1))
                errs["action"].append(np.abs(an - a1)[m].max(-1))
                errs["p_g"].append(np.abs(pgn - pg)[m].max(-1))
                errs["argmax_agree"].append((prob.argmax(-1) == chosen)[m].mean(-1))
                errs["p_sampled"].append(p_ch[m].mean(-1))
                pu = (1 - pol.unimix) * prob + pol.unimix / pol.C
                errs["p_expected"].append((pu * prob).sum(-1)[m].mean(-1))
            first[:] = False
            st, obs, _, term, _ = step_b(st, jnp.asarray(a1))
            alive &= ~np.asarray(term)
            if not alive.any():
                break
    res = {k: np.concatenate(v) for k, v in errs.items()}
    log(f"teacher-forced, {episodes} flights x up to {steps} steps ({len(res['deter'])} drone-steps):")
    log(f"  next memory (deter)   |numpy - JAX| max over units: median {np.median(res['deter']):.4f}  "
        f"p99 {np.percentile(res['deter'], 99):.4f}")
    log(f"  action                |numpy - JAX| max over 4:     median {np.median(res['action']):.4f}  "
        f"p99 {np.percentile(res['action'], 99):.4f}  max {res['action'].max():.4f}")
    log(f"  decoded p_g (m)       |numpy - JAX| max over 3:     median {np.median(res['p_g']):.4f}  "
        f"p99 {np.percentile(res['p_g'], 99):.4f}")
    log(f"  posterior: JAX's sampled class is the numpy argmax {100 * res['argmax_agree'].mean():.1f}% "
        f"of the time; numpy gives it p = {res['p_sampled'].mean():.3f} on average "
        f"(same distribution => {res['p_expected'].mean():.3f}; uniform => {1 / pol.C:.3f})")
    post_ok = abs(res["p_sampled"].mean() - res["p_expected"].mean()) < 0.05
    ok = np.percentile(res["action"], 99) < 0.1 and np.median(res["deter"]) < 0.05 and post_ok
    log(f"  verdict: {'PASS' if ok else 'FAIL'} (action p99 < 0.1, memory median < 0.05, posterior within 0.05)")
    return ok


class BatchFlightPlan:
    """onboard.FlightPlan for B simulated drones at once."""

    def __init__(self, meta, batch):
        f = meta["flight_plan"]
        self.table = np.asarray(f["table"], np.float32)
        self.pass_x, self.rearm_x, self.min_gap = f["pass_x"], f["rearm_x"], f["min_gap_s"]
        self.dt = 1.0 / meta["control"]["freq_hz"]
        self.index = np.zeros(batch, int)
        self.passed = np.zeros(batch, int)
        self.armed = np.ones(batch, bool)
        self.since = np.full(batch, 1e9)

    @property
    def vector(self):
        return self.table[self.index]

    def update(self, x, live):
        self.since += self.dt
        self.armed |= (~self.armed) & (x < self.rearm_x)
        inc = live & self.armed & (x > self.pass_x) & (self.since >= self.min_gap)
        self.index = np.where(inc, (self.index + 1) % len(self.table), self.index)
        self.passed += inc
        self.armed &= ~inc
        self.since = np.where(inc, 0.0, self.since)


def closed_loop(pol: Policy, meta, ccfg, episodes, laps, seed, log, oracle=False):
    import jax
    import jax.numpy as jnp
    from ctba import env as E

    reset_b, step_b = E.batched(ccfg)
    n_g = ccfg.base.track.n_gates
    fp = BatchFlightPlan(meta, episodes)
    causes = {0: "survived", 1: "hit a gate", 2: "hit the floor", 3: "diverged", 4: "wall or ceiling"}
    t0 = time.time()
    with jax.transfer_guard("allow"):
        st, obs = reset_b(jax.random.split(jax.random.key(seed), episodes))
        pol.reset(episodes)
        first = np.ones(episodes, bool)
        alive, finished = np.ones(episodes, bool), np.zeros(episodes, bool)
        lag = np.zeros(episodes, int)            # worst |fp index count - simulator gate count|
        for t in range(ccfg.base.max_steps):
            o = {k: np.asarray(v) for k, v in obs.items() if not k.startswith("log/")}
            plan = o["flight_plan"] if oracle else fp.vector
            parts = {"rates": o["rates"], "acc": o["acc"], "att": o["att"], "flight_plan": plan}
            vec = np.concatenate([np.asarray(parts[k], np.float32).reshape(episodes, -1) for k in pol.vec_keys], -1)
            action, p_g = pol.step(unpack(o["mask"]), vec, first)
            first[:] = False
            live = alive & ~finished
            fp.update(p_g[:, 0], live)
            st2, obs2, _, term, _ = step_b(st, jnp.asarray(action, jnp.float32))
            hold = jnp.asarray(~live)
            sel = lambda x, y: jnp.where(hold.reshape((-1,) + (1,) * (x.ndim - 1)), x, y)  # noqa: E731
            st = jax.tree.map(sel, st, st2)
            obs = jax.tree.map(sel, obs, obs2)
            gates = np.asarray(E.gates_passed(st))
            lag = np.where(live, np.maximum(lag, np.abs(fp.passed - gates)), lag)
            terminated = np.asarray(term) & live
            finished |= live & ~terminated & (gates >= laps * n_g)
            alive &= ~terminated
            if (finished | ~alive).all():
                break
        cause = np.asarray(st.term_cause)
        gates = np.asarray(E.gates_passed(st))
    succ = finished.mean()
    fails = {}
    for i in np.nonzero(~finished)[0]:
        fails[causes[int(cause[i])]] = fails.get(causes[int(cause[i])], 0) + 1
    kind = "simulator's own index (oracle)" if oracle else "decoded gate position (as on the drone)"
    log(f"closed loop, numpy policy, {episodes} flights, {laps} lap(s), flight plan from the {kind}:")
    log(f"  success {100 * succ:.1f}%   failures {fails}   gates passed mean {gates.mean():.1f}   "
        f"({time.time() - t0:.0f} s)")
    if not oracle:
        log(f"  flight-plan index vs simulator gate count: in sync on {100 * (lag <= 1).mean():.0f}% of flights "
            f"(off by >1 at some point on {(lag > 1).sum()})")
    return succ


def write_selftest(bundle, ccfg, path, steps, seed):
    """Sequential run of the numpy port on simulator inputs with fixed noise: what the
    drone-side runtimes (numpy, ONNX/TensorRT) must reproduce bit-for-bit-ish."""
    import jax
    import jax.numpy as jnp
    from ctba import env as E

    pol = Policy(bundle)
    reset_b, step_b = E.batched(ccfg)
    rng = np.random.default_rng(seed)
    rec = {k: [] for k in ("mask", "vec", "is_first", "gumbel", "action", "deter", "stoch", "p_g")}
    with jax.transfer_guard("allow"):
        st, obs = reset_b(jax.random.split(jax.random.key(seed), 1))
        pol.reset(1)
        for t in range(steps):
            o = {k: np.asarray(v) for k, v in obs.items() if not k.startswith("log/")}
            mask = unpack(o["mask"])
            vec = np.concatenate([o[k].reshape(1, -1) for k in pol.vec_keys], -1).astype(np.float32)
            g = -np.log(-np.log(rng.uniform(1e-9, 1 - 1e-9, (1, pol.S, pol.C)))).astype(np.float32)
            action, p_g = pol.step(mask, vec, [t == 0], gumbel=g)
            for k, v in (("mask", mask), ("vec", vec), ("is_first", np.array([t == 0])), ("gumbel", g),
                         ("action", action), ("deter", pol.deter), ("stoch", pol.stoch), ("p_g", p_g)):
                rec[k].append(np.asarray(v)[0])
            st, obs, _, term, _ = step_b(st, jnp.asarray(action, jnp.float32))
            if bool(np.asarray(term)[0]):
                break
    np.savez_compressed(path, **{k: np.stack(v) for k, v in rec.items()})
    return len(rec["action"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--track", default="team44up")
    ap.add_argument("--ref-episodes", type=int, default=4)
    ap.add_argument("--ref-steps", type=int, default=400)
    ap.add_argument("--closed-loop", type=int, default=0, help="simulated flights with the numpy port")
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--oracle", action="store_true", help="also fly closed loop with the simulator's index")
    ap.add_argument("--seed", type=int, default=20000)
    args = ap.parse_args()

    import jax
    import ruamel.yaml as yaml
    from ctba import tasks
    from ctba.embodied import Ctba

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    params, step, folder = load_params(args.snapshot)
    cfg = yaml.YAML(typ="safe").load((args.snapshot / "config.yaml").read_text())
    weights = {k: np.asarray(v, np.float32) for k, v in params.items() if k.startswith(KEEP)}
    meta = make_meta(cfg, weights, step, folder, args.track)
    np.savez(out / "policy_weights.npz", **{k.replace("/", "|"): v for k, v in weights.items()})
    (out / "policy_meta.json").write_text(json.dumps(meta, indent=1))
    n = sum(v.size for v in weights.values())
    log(f"checkpoint {folder}  step {step:,}")
    log(f"exported {len(weights)} tensors, {n / 1e6:.2f} M parameters -> {out}")

    pol = Policy(out, seed=args.seed)
    ccfg = tasks.make_config(f"ce_{args.track}", max_steps=cfg["env"]["ctba"]["max_steps"])
    ccfg = ccfg._replace(base=ccfg.base._replace(train_fraction=0.0))   # every flight from the floor

    agent, _ = build_agent(args.snapshot, Ctba(f"ce_{args.track}"))
    ok = teacher_forced(agent, pol, ccfg, args.ref_episodes, args.ref_steps, args.seed, log)
    del agent

    k = write_selftest(out, ccfg, out / "selftest.npz", 200, args.seed + 1)
    log(f"selftest.npz: {k} steps of inputs and expected outputs for the drone-side runtimes")

    if args.closed_loop:
        closed_loop(pol, meta, ccfg, args.closed_loop, args.laps, args.seed, log)
        if args.oracle:
            closed_loop(Policy(out, seed=args.seed), meta, ccfg, args.closed_loop, args.laps,
                        args.seed, log, oracle=True)
    (out / "export_report.txt").write_text("\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
