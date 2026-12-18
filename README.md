# DETR ResNet-50 · COCO 2017 검출 성능 분석

[공식 DETR 구현](https://github.com/facebookresearch/detr)의 공개 체크포인트를 COCO 2017 검증 이미지 5,000장으로 평가했습니다. 같은 모델이라도 객체 크기에 따라 얼마나 다른 결과가 나오는지 비교했습니다.

[평가 보고서](report.md) · [평가 코드](main.py) · [데이터 로더](datasets/coco.py) · [모델 구현](models/)

## 1. 전체 AP와 객체 크기별 AP

| 평가 기준 | 전체 | 소형 | 중형 | 대형 |
| --- | ---: | ---: | ---: | ---: |
| AP (IoU 0.50~0.95) | 0.4201 | 0.2048 | 0.4583 | 0.6106 |

소형 객체의 AP는 대형보다 0.4058 낮았습니다. 작은 객체 검출기를 비교할 때는 전체 AP와 함께 소형 객체의 AP도 따로 확인해야 합니다. 같은 평가에서 AP50은 0.6235, AP75는 0.4420이었습니다.

## 2. COCO 검증 결과 재현

[main.py](main.py)는 `--eval`을 처리하기 전에 학습과 검증 데이터셋을 모두 생성합니다. 검증만 하는 경우에도 두 주석 파일을 준비하세요.

<details>
<summary>가상환경과 PyTorch 설치 확인</summary>

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> `torch`, `torchvision` GPU 패키지는 시스템 CUDA 버전에 맞춰 설치해야 합니다. 다른 CUDA 런타임이 필요하다면 https://pytorch.org/get-started/locally/ 에서 안내하는 wheel을 참고해 버전을 맞춰주세요.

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

</details>

<details>
<summary>COCO 이미지와 주석 디렉터리</summary>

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

</details>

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

### 출력값 비교

`outputs/eval_r50/eval.pth`와 콘솔의 COCO 지표를 [기존 보고서](report.md)와 대조합니다. 표의 0.4201은 100점 단위 표기로 42.01입니다. 같은 결과인지 비교하려면 사용한 체크포인트, 평가 분할, `--no_aux_loss` 설정이 일치해야 합니다.

## 3. 이미지 한 장만 시험하는 경우

COCO 전체를 준비하지 않고도 Torch Hub를 이용해 한 이미지의 출력 구조를 확인할 수 있습니다. 이 경로는 공식 저장소의 모델을 불러오므로 로컬 코드 변경을 검증할 때는 앞의 평가 절차를 사용하세요.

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

## 4. 체크포인트를 새로 학습하는 경우

<details>
<summary>단일 GPU, 재개 학습 및 다중 GPU 명령</summary>

### 단일 GPU 기본 학습

```bash
python main.py \
  --coco_path ./data/coco \
  --output_dir outputs/train_r50 \
  --epochs 300 \
  --batch_size 2
```

### 체크포인트에서 학습 재개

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

Slurm 환경에서는 `run_with_submitit.py` 스크립트도 사용할 수 있습니다.

</details>

## 5. 실행 문제 확인

| 증상 | 확인할 항목 |
| --- | --- |
| COCO 경로 오류 | `--coco_path` 아래의 `annotations`, `train2017`, `val2017` 구조 |
| CUDA를 찾지 못함 | PyTorch·Torchvision과 CUDA 런타임의 호환성 |
| 평가가 느림 | 데이터가 저장된 디스크의 속도와 `--num_workers` 설정 |

Carion et al., *End-to-End Object Detection with Transformers*, ECCV 2020. [라이선스](LICENSE)
