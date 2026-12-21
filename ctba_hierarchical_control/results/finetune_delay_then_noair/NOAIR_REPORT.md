# AIRMODE-off mixer (params.noair_thrust), lr 1e-5, after the run's own final

continued from step 2,700,000 (the run's last checkpoint, same replay), trained on h3, scored on g1rn with argmax latents
flags: `--batch_length 256 --agent.opt.lr 1e-5 --agent.imag_loss.actent 1e-4 --agent.imag_loss.actsmooth 0.02`

## Every point (100 flights each, 3 laps, seed 20000)

| step | stage | success |
|---|---|---|
| 700,000 (the run) | g1r | 54.0%, |da| 0.055, G1 within +-0.15 m 64% |
| 1,200,000 (the run) | g1r | 55.0%, |da| 0.059, G1 within +-0.15 m 65% |
| 1,700,000 (the run) | g1r | 69.0%, |da| 0.061, G1 within +-0.15 m 70% |
| 2,200,000 (the run) | g1r | 58.0%, |da| 0.056, G1 within +-0.15 m 60% |
| 2,700,000 (the run) | g1r | 72.0%, |da| 0.054, G1 within +-0.15 m 62% |
| 2,950,000 (N) | g1rn | 50.0%, |da| 0.057, G1 within +-0.15 m 58% |
| 3,200,000 (N) | g1rn | 61.0%, |da| 0.053, G1 within +-0.15 m 69% |
| 3,450,000 (N) | g1rn | 54.0%, |da| 0.057, G1 within +-0.15 m 61% |
| 3,700,000 (N) | g1rn | 44.0%, |da| 0.059, G1 within +-0.15 m 70% |

## Final (g1rn)

winner: `hierarchy_control/logdir/ctba-delay-team44up-20261207-183731/snapshots/step_000003200000` (step 3,200,000; snapshots/best_noair)

- g1rn 3 laps, 300 flights, hierarchy_control/logdir/ctba-delay-team44up-20261207-183731/snapshots/step_000003200000: 57.0%, |da| 0.052, G1 within +-0.15 m 63%
- g1rn 3 laps, 300 flights, hierarchy_control/logdir/ctba-delay-team44up-20261207-183731/snapshots/step_000001700000: 55.3%, |da| 0.059, G1 within +-0.15 m 60%
- g1rn 3 laps, 300 flights, hierarchy_control/logdir/ctba-delay-team44up-20261207-183731/snapshots/step_000003450000: 55.0%, |da| 0.055, G1 within +-0.15 m 65%
- gsn 3 laps (stress): 33.0%, |da| 0.050, G1 within +-0.15 m 51%
- g1rn 3 laps, sampled latents: 62.0%, |da| 0.044, G1 within +-0.15 m 69%
- g1r 3 laps, argmax latents: 64.0%, |da| 0.053, G1 within +-0.15 m 70%

Fly it only with AIRMODE off on the FC (`feature -AIRMODE`, no AIR mode on a switch).
Deploy with the usual export (deploy/export_policy.py) from snapshots/best_noair.
