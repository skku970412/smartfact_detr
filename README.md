DETR (llama_young)
==================

이 포크는 원본 DETR 모델 코드를 유지하면서 최신 PyTorch 스택에서 바로 실행되도록 워크플로를 정리한 버전입니다. 아래 설명은 모두 `/home/work/llama_young/detr` 디렉터리 안에서 작업한다고 가정합니다.

---

## 1. 환경 구성

```bash
cd /home/work/llama_young/detr
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> 🔎 `torch`, `torchvision` GPU 패키지는 시스템 CUDA 버전에 맞춰 설치해야 합니다. 다른 CUDA 런타임이 필요하다면 https://pytorch.org/get-started/locally/ 에서 안내하는 wheel을 참고해 버전을 맞춰주세요.

설치 확인:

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
/home/work/llama_young/detr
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
3. 실험 시에는 항상 `--coco_path /home/work/llama_young/detr/data/coco` 를 인자로 전달합니다.

---

## 3. 빠른 평가 (논문 재현)

```bash
source .venv/bin/activate
python main.py \
  --batch_size 2 \
  --no_aux_loss \
  --eval \
  --resume https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth \
  --coco_path /home/work/llama_young/detr/data/coco \
  --output_dir outputs/eval_r50
```

- `outputs/eval_r50/log.txt` 에는 지표와 설정이 기록됩니다.
- `outputs/eval_r50/eval/latest.pth` 는 COCO 평가 결과를 직렬화한 파일입니다.
- 실행이 정상이라면 `val2017` 기준 AP ≈ 42, AP50 ≈ 62가 출력되며 이는 원 논문의 Table 1과 동일합니다.

---

## 4. 학습 레시피

### 단일 GPU 기본 학습

```bash
python main.py \
  --coco_path /home/work/llama_young/detr/data/coco \
  --output_dir outputs/train_r50 \
  --epochs 300 \
  --batch_size 2
```

체크포인트에서 이어서 학습:

```bash
python main.py \
  --coco_path /home/work/llama_young/detr/data/coco \
  --resume outputs/train_r50/checkpoint.pth
```

### 다중 GPU (torchrun)

```bash
torchrun --nproc_per_node=8 main.py \
  --coco_path /home/work/llama_young/detr/data/coco \
  --batch_size 2 \
  --epochs 300 \
  --output_dir outputs/train_r50_ddp
```

슬럼(초퍼) 환경에서는 기존 `run_with_submitit.py` 스크립트도 사용할 수 있습니다.

---

## 5. 추론 유틸리티

단일 이미지를 대상으로 추론하고 시각화하는 예시:

```python
from PIL import Image
import torch
from torchvision import transforms

model = torch.hub.load("facebookresearch/detr:main", "detr_resnet50", pretrained=True)
model.eval()

image = Image.open("sample.jpg")
transform = transforms.Compose([
    transforms.Resize(800),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

inputs = transform(image).unsqueeze(0)
outputs = model(inputs)
```

`util/plot_utils.py`를 참고하면 Matplotlib으로 결과를 쉽게 그릴 수 있습니다.

---

## 6. 내보내기(ONNX 등)

```bash
python main.py \
  --eval \
  --resume path/to/checkpoint.pth \
  --coco_path /home/work/llama_young/detr/data/coco \
  --output_dir outputs/export_test

python - <<'PY'
import torch, onnx
from models.detr import build
from main import get_args_parser

args = get_args_parser().parse_args([])
model, _, _ = build(args)
dummy = torch.randn(1, 3, 800, 800)
torch.onnx.export(model, dummy, "detr.onnx", opset_version=17)
PY
```

`onnxruntime`는 내보낸 모델을 검증하기 위해 `requirements.txt`에 포함돼 있습니다.

---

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

---

## smartfact_detr 참고

이 저장소는 smartfact 프로젝트 실험을 위한 DETR 환경을 기반으로 합니다. 프로젝트 전용 설정이나 코드 변경 사항은 별도 브랜치나 PR로 관리하세요.
