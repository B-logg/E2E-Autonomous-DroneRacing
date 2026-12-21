# GateNet

카메라 영상에서 게이트 마스크를 뽑는 분할 네트워크입니다. 직접 모터 제어와 CTBA 정책이 함께 씁니다.

| 파일 | 내용 |
|---|---|
| `model.py`, `losses.py` | U-Net 구조와 다중 해상도 손실 |
| `data.py`, `preprocess.py` | 데이터 로딩·증강, 실제 렌즈 → 기준 카메라 모델 변환 |
| `train_gatenet.py` | 학습: `python gatenet/train_gatenet.py --data <데이터 폴더> --gate orange` |
| `export_gatenet.py` | 학습된 가중치 → ONNX |
| `tests/` | `python -m pytest gatenet/tests` |

데이터 폴더 형식은 [`direct_motor_control/docs/datasets.md`](../direct_motor_control/docs/datasets.md)에 있습니다.
데이터셋과 가중치는 저장소에 없습니다.
