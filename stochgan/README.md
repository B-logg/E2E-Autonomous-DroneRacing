# StochGAN

깨끗한 렌더링 마스크를 실제 GateNet 출력처럼 바꾸는 생성기와 관련된 도구입니다.

| 경로 | 내용 |
|---|---|
| `export_stochgan_masks.py` | 학습 데이터 중 렌더링 마스크 쪽을 시뮬레이터에서 생성 |
| `convert_stochgan.py` | 학습된 PyTorch 생성기 → JAX에서 읽는 `.npz` |
| `mask_analysis/` | 생성된 마스크와 실제 비행 마스크 비교 분석 |

- 시뮬레이터 안에서 생성기를 돌리는 코드: `direct_motor_control/skydreamer/gan.py`
- 이 마스크로 하는 추가 학습: `ctba_hierarchical_control/training/finetune_stochgan.py`
