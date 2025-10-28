## DETR 평가 리포트

- 실행일: 2025-10-28
- 커밋 기준: `6656363b51815325fa89b8c50a14e55516b87adb`
- 실행 명령어:
  ```bash
  python main.py \
    --batch_size 2 \
    --no_aux_loss \
    --eval \
    --resume https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth \
    --coco_path /home/work/llama_young/detr/data/coco \
    --output_dir outputs/eval_report
  ```
- 사용 장비: CUDA 가용 GPU 1개 (PyTorch 2.x 환경)
- 데이터셋: COCO 2017 val (5k 이미지)

### 주요 결과

| 지표 | 값 |
| --- | --- |
| AP@[0.50:0.95] (all) | **0.4201** |
| AP@0.50 (all) | 0.6235 |
| AP@0.75 (all) | 0.4420 |
| AP@[0.50:0.95] (small) | 0.2048 |
| AP@[0.50:0.95] (medium) | 0.4583 |
| AP@[0.50:0.95] (large) | 0.6106 |
| AR@[0.50:0.95, maxDets=1] | 0.3333 |
| AR@[0.50:0.95, maxDets=10] | 0.5326 |
| AR@[0.50:0.95, maxDets=100] | 0.5742 |

- 평균 손실: 1.1979 (`loss_ce`: 0.4904, `loss_bbox`: 0.2247, `loss_giou`: 0.4828)
- 평균 분류 오류(`class_error`): 14.29%
- 전체 평가 시간: 약 2분 21초 (총 2,500 iteration, 0.0568s/it)

### 분석 및 코멘트

1. **성능 검증**  
   - ResNet50 백본 사전학습 모델 기준 논문(AP 42)과 동일한 수준의 성능이 재현됨.
   - 작은 물체에서 AP가 0.20대로 낮은 것은 DETR-R50의 알려진 한계와 일치.

2. **실행 환경**  
   - 현재 환경은 PyTorch 2.x + CUDA 기반으로, TorchScript 경고 외에는 문제 없음.
   - `torchvision.models`에서 `pretrained` 파라미터 관련 경고가 발생하지만 동작에는 영향 없음.

3. **산출물**  
   - COCO 평가 결과 텐서는 `outputs/eval_report/eval.pth`에 저장.
   - 추가 로그 파일은 생성되지 않으므로 재현 시 콘솔 로그를 별도로 저장하는 것을 권장.

### 개선 또는 후속 작업 제안

1. `--output_dir` 하위에 `log.txt` 저장을 원한다면 학습 루프에서만 기록되므로, 추후 평가-only 경로에서도 로그를 남기도록 코드 보강 검토.
2. 다양한 배치 크기/추론 크기(예: `--masks`, `--eval_size`)에 대한 실험을 추가하여 속도-성능 트레이드오프 분석 가능.
3. 스마트팩트 전용 데이터셋으로 전이 학습 계획 시, 현재 리포트의 baseline 지표를 기준값으로 활용.
