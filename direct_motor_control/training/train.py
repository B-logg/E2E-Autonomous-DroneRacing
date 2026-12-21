#!/usr/bin/env python3
"""Drive the paper's three-phase training schedule (section III-A).

DreamerV3 has no mid-run config schedule, so each phase is a separate
invocation resuming from the previous phase's checkpoint in the same logdir.

  small tracks (17M steps, ~50 h on one A100 80GB)
    phase 1   0 ->  8M   defaults
    phase 2   8M -> 13M  batch_length 64 -> 256   (long-horizon parameter ID)
    phase 3  13M -> 17M  actent 3e-4 -> 1e-5, lr 4e-5 -> 2e-6   (fine-tune)

  big track (35M steps; III-D)
    phase boundaries move to 23M and 31M, train_ratio 64, symlog off.

  --finetune (run 6, 9M steps; docs/deviations.md)
    fine-tune a finished paper-drone agent on our hardware, switching our
    conditions on a few at a time (skydreamer/hardware.py, HW_STAGES):
    stage 1   0   -> 0.5M  hw1: camera forward, our FOV, 2.4 m frame
    stage 2   0.5 -> 1.5M  hw2: + our 2.1 m frame
    stage 3   1.5 -> 3M    hw3: + our thrust-to-weight
    stage 4   3   -> 7M    hw:  + our gate window (the full profile)
    stage 5   7   -> 9M    hw, the paper's phase-3 fine-tune settings
    Stages 1-4 use the paper's phase-2 settings.  The agent to start from is
    passed as --run.from_checkpoint (./run.sh --finetune does this).

  --finetune team (run 7, 10M steps; docs/deviations.md)
    fine-tune run 6 onto our real track and gate (track.TEAM_TRACK):
    stage 1   0   -> 1.5M  hwg_inverted_loop: our real gate on the layout it knows
    stage 2   1.5 -> 4M    hwg_team: our track, window 0.60
    stage 3   4   -> 7M    hw_team:  our track, window 0.50
    stage 4   7   -> 10M   hw_team, the paper's phase-3 fine-tune settings
    (./run.sh --finetune <ckpt> --team)

  --finetune team10 (run 7k, 3M steps; docs/deviations.md)
    run 7f's 3M agent, phase-3 settings, 7f's conditions (hwa_) on the track
    with G1 and G4 raised 0.5 m (track.TEAM44UP_TRACK):
    stage 1   0   -> 3M    hwa_team44up
    (./run.sh --finetune <run 7f 3M ckpt> --team10)

  --finetune oracle (run 7j, a diagnostic, 2M steps; docs/deviations.md)
    run 7f's 3M agent converted by training/oracle_ckpt.py, phase-3 settings:
    stage 1   0   -> 2M    hwo_team: as hwa_team, with the true state
                           (env.ORACLE_KEYS) as observation `true_state`
    (./run.sh --finetune <converted ckpt> --oracle)

  --finetune team9 (run 7i, 2M steps; docs/deviations.md)
    run 7f's 3M agent, phase-3 settings throughout:
    stage 1   0   -> 2M    hwi_team: as hwa_team, with progress paid along each
                           gate's approach line (track.APPROACH: G1 0.4, G2 1.0,
                           G3 0.8, G4 1.2 m) and a reward for being on it where
                           it starts (track.approach_reward)
    (./run.sh --finetune <run 7f 3M ckpt> --team9)

  --finetune team8 (run 7h, 2M steps; docs/deviations.md)
    run 7f's 3M agent, phase-3 settings throughout:
    stage 1   0   -> 2M    hwl_team: as hwa_team, plus a cost on the lowest prop
                           tip under 2 cm before the airframe is clear of the
                           floor (track.launch_tip_penalty)
    (./run.sh --finetune <run 7f 3M ckpt> --team8)

  --finetune team7 (run 7g, 3M steps; docs/deviations.md)
    run 7f's 3M agent, phase-3 settings throughout:
    stage 1   0   -> 3M    hwm_team: as hwa_team, plus a gate margin: the
                           airframe's worst point at the real plane charged
                           beyond 0.45 m (track.gate_margin_penalty)
    (./run.sh --finetune <run 7f 3M ckpt> --team7)

  --finetune team6 (run 7f, 5M steps; docs/deviations.md)
    run 7e's 3M agent, phase-3 settings throughout:
    stage 1   0   -> 5M    hwa_team: as hwf_team, with the real gate plane scored
                           and tested on the whole airframe (track.swept_offset),
                           an altitude margin (track.altitude_penalty) and twice
                           the floor penalty; the mask erosion thins our frame by
                           0.25 px instead of wiping it (track.ERODE_PX)
    (./run.sh --finetune <run 7e 3M ckpt> --team6)

  --finetune team5 (run 7e, 3M steps; docs/deviations.md)
    run 7b's 8M agent, phase-3 settings throughout:
    stage 1   0   -> 3M    hwf_team: as hwr_team, plus the floor penalty
                           (track.floor_penalty); every evaluation-column flight
                           launches from the floor 1.8-2.0 m before G1 (track.LAUNCH)
    (./run.sh --finetune <run 7b ckpt> --team5)

  --finetune team4 (run 7d, 2M steps; docs/deviations.md)
    run 7b's 8M agent, phase-3 settings throughout:
    stage 1   0   -> 2M    hwr_team: train window 0.45, run 7b's speed penalty,
                           crash at the real floor (track.FLOOR)
    (./run.sh --finetune <run 7b ckpt> --team4)

  --finetune team3 (run 7c, 3M steps; docs/deviations.md)
    run 7b's 8M agent, phase-3 settings throughout:
    stage 1   0   -> 3M    hwp_team: train window 0.45 (= eval), speed penalty 5x progress (was 2x)
    (./run.sh --finetune <run 7b ckpt> --team3)

Usage:
  python training/train.py --logdir ~/logdir/sd/run1
  python training/train.py --logdir ~/logdir/sd/big1 --preset big
  python training/train.py --logdir ~/logdir/sd/run1 --from-phase 2   # resume
  python training/train.py --logdir ~/logdir/sd/ft1 --finetune --run.from_checkpoint <ckpt>
  python training/train.py --logdir ~/logdir/sd/ft2 --finetune team --run.from_checkpoint <ckpt>
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MAIN = ROOT / "third_party" / "dreamerv3" / "dreamerv3" / "main.py"

PRESETS = {
    "small": dict(configs="skydreamer", boundaries=(8e6, 13e6, 17e6)),
    "big": dict(configs="skydreamer_big", boundaries=(23e6, 31e6, 35e6)),
}

# Phase 2 and 3 overrides, exactly as the paper words them.
PHASE_ARGS = {
    1: [],
    2: ["--batch_length", "256"],
    3: [
        "--batch_length", "256",
        "--agent.imag_loss.actent", "1e-5",
        "--agent.opt.lr", "2e-6",
    ],
}

# Only the agent is loaded from the checkpoint, not its step counter, so these
# count fine-tuning steps from 0.  Phase 2's settings are the ones run 3 kept
# improving under (73% -> 91% between 6M and 11M) without forgetting what it
# could already fly.  They also put the exploration entropy back to 3e-4, which a
# new layout needs: the agent being loaded ended on phase 3's 1e-5.
FINETUNE = {
    # run 6: run 3's paper-drone agent onto our drone, 5% -> 69% (physical, 5 laps)
    "hw": [
        (0.5e6, "hw1_inverted_loop", PHASE_ARGS[2]),
        (1.5e6, "hw2_inverted_loop", PHASE_ARGS[2]),
        (3.0e6, "hw3_inverted_loop", PHASE_ARGS[2]),
        (7.0e6, "hw_inverted_loop", PHASE_ARGS[2]),
        (9.0e6, "hw_inverted_loop", PHASE_ARGS[3]),
    ],
    # run 7: run 6 onto our real track.  Run 6 scored 15% with our gate on its own
    # layout and 0% on our layout, so the gate goes first; and run 6's biggest gain
    # (33% -> 66%) came at its switch to phase 3, so that stage gets 3M again.
    "team": [
        (1.5e6, "hwg_inverted_loop", PHASE_ARGS[2]),
        (4.0e6, "hwg_team", PHASE_ARGS[2]),
        (7.0e6, "hw_team", PHASE_ARGS[2]),
        (10.0e6, "hw_team", PHASE_ARGS[3]),
    ],
    # run 7b: run 7's 4M agent (0% on our track: it reached G2 at ~14 m/s and hit
    # the ceiling or the far wall), now under the room's speed limit
    # (track.V_CAP) and with demonstrations in the buffer.  It restarts at the
    # wider window, then follows run 7's last two stages.
    "team2": [
        (3.0e6, "hwg_team", PHASE_ARGS[2]),
        (6.0e6, "hw_team", PHASE_ARGS[2]),
        (8.0e6, "hw_team", PHASE_ARGS[3]),
    ],
    # run 7c: run 7b's 8M agent, at the real window and a steeper speed penalty
    # (hardware `hwp_`).  Phase 3 throughout: the agent already flies the track,
    # and run 7b's precision came with phase 3 (10% -> 40% physical), which phase
    # 2's exploration entropy would spend again.  No demonstrations.
    "team3": [
        (3.0e6, "hwp_team", PHASE_ARGS[3]),
    ],
    # run 7d: run 7b's 8M agent again (37.5%; 7c's 3M was 25.5%), at 7c's window
    # with 7b's speed penalty, on the floor that is really there (track.FLOOR).
    "team4": [
        (2.0e6, "hwr_team", PHASE_ARGS[3]),
    ],
    # run 7e: run 7b's 8M agent again -- not 7d's, which got worse as it trained
    # (37.5% -> 32.0%; it learned to fly lower under the real floor) -- launched
    # from the floor in front of G1 (track.LAUNCH) and penalized for a sink it
    # could no longer stop (track.floor_penalty).  3M rather than 2M: taking off
    # is new to it.  Phase 3 still: run 7d changed behaviour visibly within 1M of it.
    "team5": [
        (3.0e6, "hwf_team", PHASE_ARGS[3]),
    ],
    # run 7f: run 7e's 3M agent (it takes off; 36.5% over 3 laps once the erosion no
    # longer wipes our frame), held to the airframe at the real opening and to an
    # altitude margin above the floor (hardware `hwa_`).  5M: run 7e was still
    # improving at 3M (one lap 34.5 -> 37.0 -> 48.5% over its last 1M).
    "team6": [
        (5.0e6, "hwa_team", PHASE_ARGS[3]),
    ],
    # run 7g: run 7f's 3M agent (82.0% one lap, 42.0% three; its 4M fell to 70.5% /
    # 38.5% as G2 got worse), with a gate margin on the airframe (hardware `hwm_`).
    # 3M, snapshots every 0.5M: 7f peaked at 3M of fine-tuning, so pick the best.
    "team7": [
        (3.0e6, "hwm_team", PHASE_ARGS[3]),
    ],
    # run 7h: run 7f's 3M agent again (7g's best matched it, 46.2 vs 42.2% over 3
    # laps at n=400, paired p=0.25), with a cost on leaning before the airframe is
    # off the floor (hardware `hwl_`).  2M, snapshots every 0.5M: 7f peaked at 3M
    # of fine-tuning and 7g at or before 1.5M, so pick the best with run_compare.sh.
    "team8": [
        (2.0e6, "hwl_team", PHASE_ARGS[3]),
    ],
    # run 7i: run 7f's 3M agent again (7h's 1.5M lost to it, 25.0 vs 46.2% over 3
    # laps), with each gate's approach line (hardware `hwi_`).  2M, snapshots every
    # 0.25M: every run from 7f's 3M so far was worse by 1.5M, so pick the best.
    "team9": [
        (2.0e6, "hwi_team", PHASE_ARGS[3]),
    ],
    # run 7j, a diagnostic: run 7f's 3M agent, converted by training/oracle_ckpt.py,
    # with the true state as an input (hardware `hwo_`) and 7f's settings otherwise.
    # How far does the policy get once nothing has to be estimated?
    "oracle": [
        (2.0e6, "hwo_team", PHASE_ARGS[3]),
    ],
    # run 7k: run 7f's 3M agent with 7f's settings, on G1 and G4 raised 0.5 m (the
    # team builds stands in 0.5 m steps).  Run 7j showed the floor crashes are the
    # altitude estimate (G3->G4 3.3 -> 0.5%, G4->G1 3.6 -> 0.4% per attempt with the
    # true state); 0.5 m of room covers the 0.17-0.24 m it is off by.  Scored as it
    # is, 7f's agent decodes G1 and G4 at their old height (+0.52, +0.42 m): the world
    # model has to relearn the layout, hence 3M rather than 2M.  Only the track changes.
    "team10": [
        (3.0e6, "hwa_team44up", PHASE_ARGS[3]),
    ],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--preset", default="small", choices=sorted(PRESETS))
    ap.add_argument("--from-phase", type=int, default=1,
                    help="1-3, or a stage of the --finetune schedule")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hw", action="store_true",
                    help="train on our drone and gate (docs/hardware.md): the hw_* task")
    ap.add_argument("--finetune", nargs="?", const="hw", default=None, choices=sorted(FINETUNE),
                    help="fine-tune a finished agent in stages: hw (run 6, our drone), "
                         "team (run 7, our real track), team2 (run 7b, from run 7's 4M "
                         "under the speed limit), team3 (run 7c, from run 7b's 8M "
                         "at the real window), team4 (run 7d, as 7c with 7b's speed "
                         "penalty and the real floor), team5 (run 7e, from run 7b's 8M: "
                         "floor launch and the floor penalty) team6 (run 7f, from "
                         "run 7e's 3M: airframe gate test, altitude margin), team7 "
                         "(run 7g, from run 7f's 3M: gate margin on the airframe), "
                         "team8 (run 7h, from run 7f's 3M: no leaning before clear of the floor), "
                         "team9 (run 7i, from run 7f's 3M: each gate's approach line), "
                         "team10 (run 7k, from run 7f's 3M: G1 and G4 raised 0.5 m) or "
                         "oracle (run 7j, a diagnostic: run 7f's 3M with the true state as an input)")
    ap.add_argument("--steps-scale", type=float, default=1.0,
                    help="multiply every phase boundary (testing the phase chain end to end)")
    ap.add_argument("--dry-run", action="store_true")
    args, extra = ap.parse_known_args()

    if not MAIN.exists():
        sys.exit(f"{MAIN} missing -- run training/setup_dreamerv3.sh first")

    preset = PRESETS[args.preset]
    # `main.py` splits the task on its first underscore: skydreamer_hw_<track>.
    track = "big" if args.preset == "big" else "inverted_loop"
    if args.finetune:
        if args.preset != "small":
            sys.exit("--finetune is defined for the small preset only")
        phases = [(steps, f"skydreamer_{task}", over) for steps, task, over in FINETUNE[args.finetune]]
    else:
        task = f"skydreamer_hw_{track}" if args.hw else None
        phases = [(steps, task, PHASE_ARGS[i + 1])
                  for i, steps in enumerate(preset["boundaries"])]
    if not 1 <= args.from_phase <= len(phases):
        sys.exit(f"--from-phase {args.from_phase}: there are only {len(phases)} phases")
    logdir = pathlib.Path(args.logdir).expanduser()

    for phase, (steps, task, over) in enumerate(phases, 1):
        if phase < args.from_phase:
            continue
        cmd = [
            sys.executable, str(MAIN),
            "--configs", preset["configs"], "size12m",
            "--logdir", str(logdir),
            "--seed", str(args.seed),
            # `run.steps` is cumulative, so each phase just raises the ceiling
            # and DreamerV3 resumes from the checkpoint already in the logdir.
            "--run.steps", f"{steps * args.steps_scale:.0f}",
            *over,
            *(["--task", task] if task else []),
            *extra,
        ]
        print(f"\n=== phase {phase} -> {steps * args.steps_scale:,.0f} steps ===\n{' '.join(cmd)}\n", flush=True)
        if args.dry_run:
            continue
        rc = subprocess.call(cmd)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
