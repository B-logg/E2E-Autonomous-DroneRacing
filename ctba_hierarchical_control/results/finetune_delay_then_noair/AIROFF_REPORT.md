# Fine-tune for airmode off: result

source: hierarchy_control/logdir/ctba-team44up-20261118-042813/snapshots/step_000016000000
trained on: h2; scored on g1r with argmax latents

## Every point (100 flights each, g1r 3 laps, seed 20000)

| step | g1r |
|---|---|
| reference (hierarchy_control/logdir/ctba-airoff-team44up-20261205-093109/snapshots/step_000001700000) | 60.0%, |da| 0.056, G1 within +-0.15 m 79% |
| 700,000 | 54.0%, |da| 0.055, G1 within +-0.15 m 64% |
| 1,200,000 | 55.0%, |da| 0.059, G1 within +-0.15 m 65% |
| 1,700,000 | 69.0%, |da| 0.061, G1 within +-0.15 m 70% |
| 2,200,000 | 58.0%, |da| 0.056, G1 within +-0.15 m 60% |
| 2,700,000 | 72.0%, |da| 0.054, G1 within +-0.15 m 62% |

## Final

winner: `hierarchy_control/logdir/ctba-delay-team44up-20261207-183731/snapshots/step_000001700000` (step 1,700,000; snapshots/best)

- g1r 3 laps, 300 flights, hierarchy_control/logdir/ctba-delay-team44up-20261207-183731/snapshots/step_000001700000: 67.7%, |da| 0.060, G1 within +-0.15 m 66%
- g1r 3 laps, 300 flights, hierarchy_control/logdir/ctba-delay-team44up-20261207-183731/snapshots/step_000002700000: 62.7%, |da| 0.054, G1 within +-0.15 m 60%
- gs 3 laps (stress, airmode off): 52.0%, |da| 0.057, G1 within +-0.15 m 61%
- g1r 3 laps, sampled latents: 65.0%, |da| 0.048, G1 within +-0.15 m 64%
- g1 3 laps (image delay 4-8), argmax latents: 60.0%, |da| 0.061, G1 within +-0.15 m 73%

Fly it only with AIRMODE off on the FC (`feature -AIRMODE`, no AIR mode on a switch).
Deploy with the usual export (deploy/export_policy.py) from snapshots/best.
