# DETR ResNet-50 · COCO 2017 객체 검출

[공식 DETR 구현](https://github.com/facebookresearch/detr)을 바탕으로 COCO 2017 검증 이미지 5,000장을 평가한 기록입니다. 공개 체크포인트를 사용했을 때 전체 AP는 **0.4201**이었고, 작은 객체에서 가장 낮았습니다.

| 평가 대상 | 전체 | 소형 | 중형 | 대형 |
| --- | ---: | ---: | ---: | ---: |
| AP (IoU 0.50~0.95) | 0.4201 | 0.2048 | 0.4583 | 0.6106 |

[평가 보고서](report.md) · [실행 진입점](main.py) · [모델 구현](models/) · [라이선스](LICENSE)

아래 예시는 저장소 루트에서 시작합니다. 이 버전의 `main.py`는 `--eval`을 처리하기 전에 학습용과 검증용 데이터셋을 모두 생성하므로 두 세트의 주석 파일이 필요합니다.

## 1. 환경 구성

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> 🔎 `torch`, `torchvision` GPU 패키지는 시스템 CUDA 버전에 맞춰 설치해야 합니다. 다른 CUDA 런타임이 필요하다면 https://pytorch.org/get-started/locally/ 에서 안내하는 wheel을 참고해 버전을 맞춰주세요.

라이브러리와 GPU 인식 상태를 확인합니다.

```bash
python - <<'PY'
import torch, torchvision, pycocotools
print("torch", torch.__version__)
print("torchvision", torchvision.__version__)
print("CUDA available?", torch.cuda.is_available())
PY
```

가상환경을 종료할 때는 `deactivate`를 입력합니다.

---

## 2. 데이터셋 구조

```
.
├── data
│   └── coco
│       ├── annotations
│       │   ├── instances_train2017.json
│       │   └── instances_val2017.json
│       ├── train2017
│       └── val2017
└── ...
```

1. COCO 2017 train/val 이미지와 annotation 압축 파일을 내려받습니다.
2. 모든 압축을 `data/coco` 아래에서 해제합니다. 공간 확보가 필요하면 해제 후 zip 파일은 삭제하세요.
3. 실험 시에는 항상 `--coco_path ./data/coco` 를 인자로 전달합니다.

---

## 3. COCO 검증 세트 평가

```bash
source .venv/bin/activate
python main.py \
  --batch_size 2 \
  --no_aux_loss \
  --eval \
  --resume https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth \
  --coco_path ./data/coco \
  --output_dir outputs/eval_r50
```

평가 전용 모드에서는 `outputs/eval_r50/eval.pth`에 COCO 경계 상자 평가 결과가 저장됩니다. `log.txt`와 `eval/latest.pth`는 학습 루프에서 사용하는 경로입니다.

## 4. 학습 레시피

### 단일 GPU 기본 학습

```bash
python main.py \
  --coco_path ./data/coco \
  --output_dir outputs/train_r50 \
  --epochs 300 \
  --batch_size 2
```

체크포인트에서 이어서 학습:

```bash
python main.py \
  --coco_path ./data/coco \
  --resume outputs/train_r50/checkpoint.pth
```

### 다중 GPU (torchrun)

```bash
torchrun --nproc_per_node=8 main.py \
  --coco_path ./data/coco \
  --batch_size 2 \
  --epochs 300 \
  --output_dir outputs/train_r50_ddp
```

슬럼(초퍼) 환경에서는 기존 `run_with_submitit.py` 스크립트도 사용할 수 있습니다.

---

## 5. 추론 유틸리티

PIL로 읽을 수 있는 이미지를 `sample.jpg`로 준비합니다. 아래 예제는 Torch Hub에서 공식 사전 학습 모델을 불러와 클래스 점수와 경계 상자의 텐서 크기를 출력합니다.

```python
from PIL import Image
import torch
from torchvision import transforms

model = torch.hub.load("facebookresearch/detr:main", "detr_resnet50", pretrained=True)
model.eval()

image = Image.open("sample.jpg").convert("RGB")
transform = transforms.Compose([
    transforms.Resize(800),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

inputs = transform(image).unsqueeze(0)
with torch.inference_mode():
    outputs = model(inputs)
print(outputs["pred_logits"].shape, outputs["pred_boxes"].shape)
```

경계 상자는 중심 좌표와 폭, 높이 형식입니다. 시각화할 때는 원본 이미지 크기에 맞춰 변환합니다.

---

## 6. 결과 비교

동일한 검증 세트와 체크포인트를 사용하고, 전체 AP와 크기별 AP를 함께 기록합니다. 위 표의 0.4201은 백분율로 42.01에 해당합니다.

## 7. 트러블슈팅

- **`AssertionError: provided COCO path ... does not exist`**  
  `annotations/`, `train2017/`, `val2017/`가 모두 들어 있는 루트를 정확히 지정했는지 확인하세요.

- **PyTorch 설치 시 CUDA 충돌**  
  `pip install torch torchvision --index-url <pytorch-cuda-wheel>` 형태로 안내되는 wheel을 사용해 재설치하세요.

- **데이터 로딩이 느림**  
  `--num_workers` 값을 늘리거나 SSD에 데이터를 두면 속도를 높일 수 있습니다. 기본값은 2입니다.

---

## 8. 참고 문헌

- Carion et al., *End-to-End Object Detection with Transformers*, ECCV 2020.  
- 공식 DETR 레포지터리: https://github.com/facebookresearch/detr
