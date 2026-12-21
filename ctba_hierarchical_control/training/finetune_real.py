#!/usr/bin/env python3
"""Fine-tune the 16M CTBA agent on the real-flight thrust model (2026-12-02).

Why and what: real_flight_tests/second_flight_20261202/analysis/FINETUNE_PLAN.md.  In short, the 2nd real flight showed that
Betaflight's airmode keeps ~1.6 g of thrust while the policy chops the throttle and swings
roll bang-bang; with that model in the simulator the 16M agent finishes 0 of 48 3-lap
flights.  This retrains it in three stages from the 16M weights, one DreamerV3 invocation
per segment in one logdir (each resumes the previous segment's checkpoint and replay):

  segment   steps (cumulative)  task  settings
  prefill   0     -> 0.2M       f1    train_ratio 0: the 16M policy fills a fresh replay
                                      with the new plant before any update
  A1        0.2M  -> 1M         f1    lr 1e-5, actent 1e-4, actsmooth 0.02, batch_length 256
            [gate] f1, 1 lap, 200 flights: 0% -> stop (nothing is being learned)
  A2        1M    -> 2M         f1    as A1          [check] f1 3 laps >= 30%
  B         2M    -> 7M         f2    actsmooth 0.04 [check] fe 3 laps >= 75%, |da| <= 0.05,
                                      floor launches cross G1 within +-0.15 m of its centre
  C         7M    -> 9M         f2    lr 2e-6, actent 3e-5, actsmooth 0.04 (phase 3), in 0.25M
                                      chunks; after each, a snapshot and fe 3 laps / 600 flights;
                                      two drops in a row -> stop
  final     the best C snapshot (its 600-flight score) against B's last (fe 3 laps, 600 flights),
            both also on the stress test fs (3 laps): the higher fe wins unless the other is
            within SELECT_TIE of it on fe and better on fs (nominal and stress both count).
            The winner also on fe 1 lap 600, fs 1 lap, ce (old plant) 3 laps, fe 3 laps --argmax.
            -> FINAL_REPORT.md, snapshots/best -> the one to deploy.

Stage lengths (FINETUNE_PLAN.md): run 6 went 5% -> 69% over 7M phase-2 + 2M phase-3 steps;
phase 3 longer than ~2M lost ground (16M -> 20M: 79.5% -> 61.5%).  9M steps at the A5000's
65 steps/s is ~38.5 h; with the evaluations ~44 h.

Weights: the 16M checkpoint is copied with its `info_dyn` decoder head widened from 30 to
35 columns (ctba.params appended thrust_tau_dn, thrust_top, j_roll, j_pitch, air_gain) and
the columns whose meaning changed (ctba.params.CHANGED_COLUMNS) zeroed, and the action- and
image-delay columns of `info_delay` zeroed (their ranges widen to 1-3 / 4-8 steps), Adam
moments included; everything else is the 16M agent as trained.

Checks marked [check] only warn (the run continues; the numbers are in finetune_real.json
and the report); [gate] stops unless --ignore-gates.

    python training/finetune_real.py --source <16M snapshot or run dir> --logdir <new run>
        [--replay-size 2.5e6] [--steps-scale 1] [--eval-episodes 200] [--final-episodes 600]
        [--ignore-gates] [--dry-run] [dreamerv3 flags...]
Re-running with the same --logdir resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import pickle
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train import MAIN, SKYDREAMER  # noqa: E402
from finetune_stochgan import checkpoint_folder  # noqa: E402

sys.path.insert(0, str(SKYDREAMER / "training"))
sys.path.insert(0, str(HERE))

COMMON = ["--batch_length", "256"]
LR_AB = ["--agent.opt.lr", "1e-5", "--agent.imag_loss.actent", "1e-4"]
LR_C = ["--agent.opt.lr", "2e-6", "--agent.imag_loss.actent", "3e-5"]
SMOOTH_A = ["--agent.imag_loss.actsmooth", "0.02"]
SMOOTH_BC = ["--agent.imag_loss.actsmooth", "0.04"]

# (name, task stage, cumulative steps, flags)
SEGMENTS = [
    ("prefill", "f1", 0.2e6, COMMON + LR_AB + SMOOTH_A + ["--run.train_ratio", "0"]),
    ("A1", "f1", 1.0e6, COMMON + LR_AB + SMOOTH_A),
    ("A2", "f1", 2.0e6, COMMON + LR_AB + SMOOTH_A),
    ("B", "f2", 7.0e6, COMMON + LR_AB + SMOOTH_BC),
]
C_START, C_END, C_CHUNK = 7.0e6, 9.0e6, 0.25e6
C_FLAGS = COMMON + LR_C + SMOOTH_BC

GATE_A1 = 0.0          # f1 1 lap after A1: stop if success <= this
CHECK_A2 = 0.30        # f1 3 laps after A2
CHECK_B = 0.75         # fe 3 laps after B
CHECK_DA = 0.05        # mean |a_t - a_t-1|
CHECK_G1 = 0.15        # m, mean G1 crossing height vs its centre (floor launches)
SELECT_TIE = 0.02      # fe success difference treated as a tie (600 flights: 95% CI ~ +-3%)


# ------------------------------------------------------------------------------ weights
def widen_info_dyn(params: dict, n_new: int, reset_cols: list[int]) -> tuple[dict, list[str]]:
    """Widen every `.../info_dyn/pred/{kernel,bias}` array (weights and optimizer moments)
    to `n_new` output columns: new columns and `reset_cols` are zero."""
    touched = []
    out = dict(params)
    for k, v in params.items():
        if "info_dyn/pred" not in k:
            continue
        a = np.asarray(v)
        n_old = a.shape[-1]
        if n_old == n_new:
            b = a.copy()
        elif n_old < n_new:
            pad = [(0, 0)] * (a.ndim - 1) + [(0, n_new - n_old)]
            b = np.pad(a, pad)
        else:
            raise SystemExit(f"{k}: checkpoint has {n_old} columns, more than the env's {n_new}")
        for c in reset_cols:
            if c < n_old:
                b[..., c] = 0.0
        out[k] = b.astype(a.dtype)
        touched.append(f"{k}: {a.shape} -> {b.shape}")
    if not touched:
        raise SystemExit("no info_dyn/pred arrays in the checkpoint (is it a CTBA agent?)")
    return out, touched


def reset_columns(params: dict, head: str, cols: list[int]) -> tuple[dict, list[str]]:
    """Zero output columns `cols` of every `.../<head>/pred/{kernel,bias}` array (weights and
    optimizer moments): their target changed meaning, the rest of the head is kept."""
    out, touched = dict(params), []
    for k, v in params.items():
        if f"{head}/pred" not in k:
            continue
        b = np.asarray(v).copy()
        b[..., cols] = 0.0
        out[k] = b
        touched.append(f"{k}: columns {cols} zeroed")
    if not touched:
        raise SystemExit(f"no {head}/pred arrays in the checkpoint")
    return out, touched


# info_delay = (camera rate, action delay, image delay), each normalized over its stage's range;
# the fine-tune widens the last two (params.ACTION_DELAY_FT / IMAGE_DELAY_FT), so they mean
# something else now.
DELAY_COLUMNS_CHANGED = [1, 2]


def prepare_weights(source: pathlib.Path, dest_root: pathlib.Path) -> pathlib.Path:
    from ctba import params as P
    src = checkpoint_folder(source)
    dest = dest_root / src.name
    if (dest / "done").exists():
        return dest
    data = pickle.loads((src / "agent.pkl").read_bytes())
    reset = [P.PARAM_NAMES.index(n) for n in P.CHANGED_COLUMNS]
    data["params"], touched = widen_info_dyn(data["params"], len(P.PARAM_NAMES), reset)
    data["params"], touched_d = reset_columns(data["params"], "info_delay", DELAY_COLUMNS_CHANGED)
    touched += touched_d
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "agent.pkl").write_bytes(pickle.dumps(data))
    (dest / "done").write_bytes(b"")
    (dest_root / "widened.txt").write_text(
        f"source {src}\ninfo_dyn columns -> {len(P.PARAM_NAMES)}, zeroed {reset} "
        f"({', '.join(P.CHANGED_COLUMNS)}); info_delay columns {DELAY_COLUMNS_CHANGED} zeroed "
        f"(action / image delay ranges widened)\n" + "\n".join(touched) + "\n")
    print("\n".join(touched))
    return dest


# ------------------------------------------------------------------------------ state
class State:
    def __init__(self, logdir: pathlib.Path):
        self.path = logdir / "finetune_real.json"
        self.d = json.loads(self.path.read_text()) if self.path.exists() else dict(done=[], evals={}, c=[], notes=[])

    def save(self):
        self.path.write_text(json.dumps(self.d, indent=2) + "\n")

    def note(self, msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M')}  {msg}"
        print(f"\n### {line}\n", flush=True)
        self.d["notes"].append(line)
        self.save()


# ------------------------------------------------------------------------------ runs
def train_segment(args, extra, logdir, task, steps, flags, first) -> int:
    # common flags (run.sh: envs, logger, platform) first; the segment's own settings after them so
    # they win (prefill's train_ratio 0, each stage's lr / actent / actsmooth); steps last
    cmd = [sys.executable, str(MAIN), "--configs", "ctba", args.size, "--logdir", str(logdir),
           "--seed", str(args.seed), "--task", f"ctba_{task}_{args.track}",
           "--replay.size", f"{args.replay_size:.0f}", *extra, *flags, "--run.steps", f"{steps:.0f}"]
    if first:
        cmd += ["--run.from_checkpoint", str(first)]
    print(" ".join(cmd), flush=True)
    (logdir / "stage").write_text(f"real:{task}:{steps:.0f}\n")
    if args.dry_run:
        return 0
    return subprocess.call(cmd)


def evaluate(args, target: pathlib.Path, stage: str, laps: int, episodes: int, tag: str = "",
             argmax: bool = False) -> dict:
    name = (f"evaluation_ctba_{laps}lap{'' if stage == 'ce' else '_' + stage}"
            f"{'_argmax' if argmax else ''}{tag}")
    summ = target / f"{name}_summary.json"
    if summ.exists():
        return json.loads(summ.read_text())
    cmd = [sys.executable, str(HERE / "evaluation" / "evaluate.py"), "--logdir", str(target),
           "--track", args.track, "--stage", stage, "--laps", str(laps), "--episodes", str(episodes),
           "--seed", str(args.eval_seed)]
    if tag:
        cmd += ["--tag", tag]
    if argmax:
        cmd += ["--argmax"]
    print(" ".join(cmd), flush=True)
    if args.dry_run:
        return dict(success=0.5, da_mean=0.1, g1_up_mean=0.0, dry=True)
    for attempt in (1, 2):
        rc = subprocess.call(cmd)
        if rc == 0 and summ.exists():
            return json.loads(summ.read_text())
        print(f"evaluation failed (rc {rc}), attempt {attempt}/2: {' '.join(cmd)}", flush=True)
    # one failed evaluation must not end a 2-day run: report it and carry on without the number
    return dict(success=None, failed=True, cmd=" ".join(cmd))


def snapshot_now(logdir: pathlib.Path) -> pathlib.Path:
    from snapshot_ckpt import snapshot
    dest, _ = snapshot(logdir, logdir / "snapshots")
    return dest


def fmt(r: dict) -> str:
    if not r:
        return "-"
    if r.get("success") is None:
        return "EVALUATION FAILED (see train.log)"
    s = f"{100 * r['success']:.1f}%"
    if r.get("da_mean") is not None:
        s += f", |da| {r['da_mean']:.3f}"
    if r.get("g1_within_015") is not None:
        s += f", G1 within +-0.15 m {100 * r['g1_within_015']:.0f}%"
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=pathlib.Path, help="16M snapshot dir or run dir (first start only)")
    ap.add_argument("--logdir", required=True, type=pathlib.Path)
    ap.add_argument("--track", default="team44up")
    ap.add_argument("--size", default="size12m")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replay-size", type=float, default=float(os.environ.get("CTBA_REPLAY_SIZE", 2.5e6)))
    ap.add_argument("--steps-scale", type=float, default=1.0, help="smoke tests only")
    ap.add_argument("--eval-episodes", type=int, default=200)
    ap.add_argument("--final-episodes", type=int, default=600)
    ap.add_argument("--eval-seed", type=int, default=20000)
    ap.add_argument("--ignore-gates", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args, extra = ap.parse_known_args()
    if not MAIN.exists() and not args.dry_run:
        sys.exit(f"{MAIN} missing: run ./run.sh --setup first")
    logdir = args.logdir.expanduser()
    logdir.mkdir(parents=True, exist_ok=True)
    st = State(logdir)
    sc = args.steps_scale
    E = args.eval_episodes

    # ---- weights (first start only)
    first = None
    if not (logdir / "ckpt" / "latest").exists():
        if args.source is None:
            sys.exit("first start needs --source <16M snapshot>")
        first = prepare_weights(args.source.expanduser(), logdir / "init_ckpt")
        st.d.setdefault("source", str(args.source.expanduser().resolve()))
        st.save()

    # ---- prefill, A1, A2, B (each followed by its evaluation, redone on resume if it is missing)
    for name, task, steps, flags in SEGMENTS:
        if name not in st.d["done"]:
            st.note(f"segment {name}: {task} -> {steps * sc:,.0f} steps")
            rc = train_segment(args, extra, logdir, task, steps * sc, flags, first)
            first = None
            if rc != 0:
                st.note(f"segment {name} exited {rc}; re-run the same command to resume")
                return rc
            st.d["done"].append(name)
            st.save()
        first = None
        if name == "A1":
            if "A1" not in st.d["evals"]:
                snap = snapshot_now(logdir) if not args.dry_run else logdir
                r1 = evaluate(args, snap, "f1", 1, E)
                r3 = evaluate(args, snap, "f1", 3, E)
                st.d["evals"]["A1"] = dict(snapshot=str(snap), f1_1lap=r1, f1_3lap=r3)
                st.save()
                st.note(f"after A1 (1M): f1 1 lap {fmt(r1)}; 3 laps {fmt(r3)}")
            r1 = st.d["evals"]["A1"]["f1_1lap"]
            if r1.get("success") is not None and r1["success"] <= GATE_A1 and not args.ignore_gates \
                    and "A2" not in st.d["done"]:
                st.note("GATE: f1 1-lap success is 0% at 1M -- nothing is being learned. Stopped. "
                        "Look at train.log / metrics.jsonl (evaluation/summarize_metrics.py); "
                        "re-run with --ignore-gates to continue anyway")
                return 3
        if name == "A2" and "A2" not in st.d["evals"]:
            snap = snapshot_now(logdir) if not args.dry_run else logdir
            r3 = evaluate(args, snap, "f1", 3, E)
            st.d["evals"]["A2"] = dict(snapshot=str(snap), f1_3lap=r3)
            st.save()
            ok = r3.get("success") is not None and r3["success"] >= CHECK_A2
            st.note(f"after A2 (2M): f1 3 laps {fmt(r3)}"
                    + ("" if ok else f"  [check] not >= {100 * CHECK_A2:.0f}% -- continuing"))
        if name == "B" and "B" not in st.d["evals"]:
            snap = snapshot_now(logdir) if not args.dry_run else logdir
            r3 = evaluate(args, snap, "fe", 3, E)
            st.d["evals"]["B"] = dict(snapshot=str(snap), fe_3lap=r3)
            st.d["c"] = [dict(step=int(steps * sc), snapshot=str(snap), success=r3.get("success"),
                              da_mean=r3.get("da_mean"))]
            st.save()
            warn = []
            if r3.get("success") is None or r3["success"] < CHECK_B:
                warn.append(f"success not >= {100 * CHECK_B:.0f}%")
            if r3.get("da_mean") is not None and r3["da_mean"] > CHECK_DA:
                warn.append(f"|da| above {CHECK_DA}")
            if r3.get("g1_up_mean") is not None and abs(r3["g1_up_mean"]) > CHECK_G1:
                warn.append(f"G1 crossing {r3['g1_up_mean']:+.2f} m from centre (> {CHECK_G1})")
            st.note(f"after B (7M): fe 3 laps {fmt(r3)}" + (f"  [check] {'; '.join(warn)} -- continuing" if warn else ""))

    # ---- C: phase 3 in chunks, evaluated, early stop on two drops in a row
    step = C_START
    if st.d["c"]:
        step = max(c["step"] for c in st.d["c"]) / sc
    while step < C_END - 1 and not st.d.get("c_stopped"):
        nxt = min(step + C_CHUNK, C_END)
        st.note(f"segment C: f2 -> {nxt * sc:,.0f} steps")
        rc = train_segment(args, extra, logdir, "f2", nxt * sc, C_FLAGS, None)
        if rc != 0:
            st.note(f"segment C exited {rc}; re-run the same command to resume")
            return rc
        snap = snapshot_now(logdir) if not args.dry_run else logdir
        r3 = evaluate(args, snap, "fe", 3, args.final_episodes)
        st.d["c"].append(dict(step=int(nxt * sc), snapshot=str(snap), success=r3.get("success"),
                              da_mean=r3.get("da_mean")))
        st.save()
        st.note(f"C at {nxt * sc:,.0f}: fe 3 laps {fmt(r3)}")
        s = [c["success"] for c in st.d["c"] if c["success"] is not None]
        if len(s) >= 3 and s[-1] < s[-2] < s[-3]:
            st.d["c_stopped"] = f"two drops in a row at {nxt * sc:,.0f}"
            st.note(f"early stop: {st.d['c_stopped']}")
        step = nxt

    # ---- final: pick, confirm on 600 flights, report
    if "final" not in st.d:
        cands = st.d["c"]
        b_end = cands[0]
        scored = [c for c in (cands[1:] or cands) if c["success"] is not None] or cands
        best_c = max(scored, key=lambda c: (c["success"] or 0.0, -(c["da_mean"] or 0.0)))
        finals = []
        for c in {b_end["snapshot"]: b_end, best_c["snapshot"]: best_c}.values():
            # C chunks were scored on final_episodes already; B's end only on eval_episodes
            tag = "_final" if c is b_end else ""
            r = evaluate(args, pathlib.Path(c["snapshot"]), "fe", 3, args.final_episodes, tag=tag)
            rs = evaluate(args, pathlib.Path(c["snapshot"]), "fs", 3, E)
            finals.append(dict(snapshot=c["snapshot"], fe=r, fs=rs, fe_s=r.get("success") or 0.0,
                               fs_s=rs.get("success") or 0.0, da=r.get("da_mean") or 0.0))
        finals.sort(key=lambda x: (x["fe_s"], -x["da"]), reverse=True)
        win = finals[0]
        if len(finals) > 1 and finals[0]["fe_s"] - finals[1]["fe_s"] <= SELECT_TIE \
                and finals[1]["fs_s"] > finals[0]["fs_s"]:
            win = finals[1]          # a tie on the nominal test: the stress test decides
        res = dict(winner=win["snapshot"], fe_3lap_600={x["snapshot"]: x["fe"] for x in finals},
                   fs_3lap_candidates={x["snapshot"]: x["fs"] for x in finals}, fs_3lap=win["fs"])
        win = pathlib.Path(win["snapshot"])
        res["fe_1lap_600"] = evaluate(args, win, "fe", 1, args.final_episodes, tag="_final")
        res["fs_1lap"] = evaluate(args, win, "fs", 1, E)
        res["ce_3lap_old_plant"] = evaluate(args, win, "ce", 3, E)
        res["fe_3lap_argmax"] = evaluate(args, win, "fe", 3, E, argmax=True)
        st.d["final"] = res
        st.save()
        best = logdir / "snapshots" / "best"
        if best.is_symlink() or best.exists():
            best.unlink()
        if not args.dry_run:
            best.symlink_to(win.resolve())
        write_report(logdir, st, sc)
        st.note(f"done. deploy {win}  (snapshots/best); report: FINAL_REPORT.md")
    return 0


def smooth_share(logdir: pathlib.Path, lo: float, hi: float):
    """Mean train/actsmooth_absmean / train/policy_return_absmean over [lo, hi) steps
    (FINETUNE_PLAN.md: 0.2-0.3 means the smoothness loss is doing real work)."""
    a, b = [], []
    path = logdir / "metrics.jsonl"
    if not path.exists():
        return None
    for line in path.open():
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            continue
        if lo <= m.get("step", -1) < hi and "train/actsmooth_absmean" in m and "train/policy_return_absmean" in m:
            a.append(m["train/actsmooth_absmean"]); b.append(m["train/policy_return_absmean"])
    return (sum(a) / len(a)) / max(sum(b) / len(b), 1e-12) if a else None


def write_report(logdir: pathlib.Path, st: State, sc: float = 1.0):
    d = st.d
    f = d["final"]
    lines = ["# Real-flight fine-tune: result", "", f"source: {d.get('source')}", "",
             "## Stage checks (200 flights unless noted)", ""]
    ev = d["evals"]
    if "A1" in ev:
        lines.append(f"- A1 (1M) f1: 1 lap {fmt(ev['A1']['f1_1lap'])}; 3 laps {fmt(ev['A1']['f1_3lap'])}")
    if "A2" in ev:
        lines.append(f"- A2 (2M) f1 3 laps: {fmt(ev['A2']['f1_3lap'])} (check >= {100 * CHECK_A2:.0f}%)")
    if "B" in ev:
        lines.append(f"- B (7M) fe 3 laps: {fmt(ev['B']['fe_3lap'])} (check >= {100 * CHECK_B:.0f}%, |da| <= {CHECK_DA}, "
                     f"G1 crossing within +-{CHECK_G1} m; mean {ev['B']['fe_3lap'].get('g1_up_mean')})")
    lines += ["", "## Stage C (fe, 3 laps, final-episodes flights each)", "", "| step | success | mean abs da |", "|---|---|---|"]
    for c in d["c"]:
        sc_ = "-" if c["success"] is None else f"{100 * c['success']:.1f}%"
        lines.append(f"| {c['step']:,} | {sc_} | {c['da_mean'] if c['da_mean'] is None else round(c['da_mean'], 3)} |")
    if d.get("c_stopped"):
        lines.append(f"\nearly stop: {d['c_stopped']}")
    lines += ["", "## Smoothness loss share (actsmooth_absmean / policy_return_absmean, target 0.2-0.3)", ""]
    for nm, lo, hi in (("A", 0.2e6, 2e6), ("B", 2e6, 7e6), ("C", C_START, C_END)):
        r = smooth_share(logdir, lo * sc, hi * sc)
        lines.append(f"- {nm}: {'-' if r is None else f'{r:.2f}'}")
    lines += ["", "## Final", "", f"winner: `{f['winner']}` (snapshots/best)", ""]
    for snap, r in f["fe_3lap_600"].items():
        lines.append(f"- fe 3 laps, {r.get('episodes')} flights, {snap}: {fmt(r)}; "
                     f"stress fs 3 laps: {fmt(f.get('fs_3lap_candidates', {}).get(snap, {}))}")
    lines.append(f"- selection: higher fe; within {100 * SELECT_TIE:.0f} points the better fs wins")
    for k in ("fe_1lap_600", "fs_3lap", "fs_1lap", "ce_3lap_old_plant", "fe_3lap_argmax"):
        lines.append(f"- {k}: {fmt(f[k])}")
    lines += ["", "Deploy with the usual export (onboard_deployment/export_policy.py) from snapshots/best.",
              "If fe_3lap_argmax beats fe 3 laps, run the onboard policy with argmax latents (gumbel = 0).", ""]
    (logdir / "FINAL_REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(main())
