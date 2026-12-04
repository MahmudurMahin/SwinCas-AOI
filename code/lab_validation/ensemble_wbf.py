"""Evaluate the saved ConvNeXtV2 and Swin checkpoints with WBF."""
import argparse
import os
from pathlib import Path

code_dir = Path(__file__).resolve().parent
repo_root = code_dir.parents[1]

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-root", type=Path, default=repo_root / "Data_COCO",
                    help="Extracted COCO dataset directory (default: Data_COCO in the repository).")
parser.add_argument("--conv-checkpoint", type=Path, required=True,
                    help="Path to the trained ConvNeXtV2 checkpoint (lab run: epoch 36).")
parser.add_argument("--swin-checkpoint", type=Path, required=True,
                    help="Path to the trained Swin checkpoint (lab run: epoch 39).")
parser.add_argument("--output-dir", type=Path, required=True,
                    help="New directory for predictions, heatmaps and evaluation reports.")
parser.add_argument("--device", default="cuda:0", help="Inference device (default: cuda:0).")
args = parser.parse_args()

data_root = args.data_root.expanduser().resolve()
img_dir = str(data_root / "val2017")
annotation_file = data_root / "annotations" / "instances_val2017.json"
output_dir = args.output_dir.expanduser().resolve()
cfg_conv = str(code_dir / "convnextv2_cascade.py")
ckpt_conv = str(args.conv_checkpoint.expanduser().resolve())
cfg_swin = str(code_dir / "swin_cascade.py")
ckpt_swin = str(args.swin_checkpoint.expanduser().resolve())

for label, path in (
    ("COCO annotations", annotation_file),
    ("ConvNeXtV2 config", Path(cfg_conv)),
    ("ConvNeXtV2 checkpoint", Path(ckpt_conv)),
    ("Swin config", Path(cfg_swin)),
    ("Swin checkpoint", Path(ckpt_swin)),
):
    if not path.is_file():
        parser.error(f"{label} not found: {path}")
if not Path(img_dir).is_dir():
    parser.error(f"Validation image directory not found: {img_dir}")
if output_dir.exists():
    parser.error(f"Choose a new output directory: {output_dir}")

import cv2
import torch
import numpy as np
from mmdet.apis import DetInferencer
from ensemble_boxes import weighted_boxes_fusion
from ensemble_reporting import EnsembleReport

CLASSES = ('SH', 'SP', 'SC', 'OP', 'MB', 'HB', 'CS', 'CFO', 'BMFO')
colors = [(0,0,255), (0,255,0), (255,0,0), (0,255,255), (255,0,255), (255,255,0), (128,0,0), (0,128,0), (0,0,128)]

save_dir = str(output_dir / "images")
Path(save_dir).mkdir(parents=True)
reporter = EnsembleReport(annotation_file, img_dir, output_dir, CLASSES)


# ==========================================
# 2. 고급 히트맵(EigenCAM) 연산 함수
# ==========================================
def compute_eigen_cam(feature_map):
    c, h, w = feature_map.shape
    x = feature_map.reshape(c, -1)

    x_centered = x - x.mean(dim=1, keepdim=True)
    U, S, Vh = torch.linalg.svd(x_centered, full_matrices=False)
    first_component = U[:, 0]

    cam = torch.matmul(first_component, x_centered).reshape(h, w)

    edge_mean = (cam[0, :].mean() + cam[-1, :].mean() + cam[:, 0].mean() + cam[:, -1].mean()) / 4
    center_mean = cam[h//4:3*h//4, w//4:3*w//4].mean()
    if edge_mean > center_mean:
        cam = -cam

    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-7)

    return cam.numpy()

# ==========================================
# 3. 모델 로드 및 PyTorch Hook 부착
# ==========================================
print(f"Loading both detectors on {args.device}...")
inf_conv = DetInferencer(model=cfg_conv, weights=ckpt_conv, device=args.device)
inf_swin = DetInferencer(model=cfg_swin, weights=ckpt_swin, device=args.device)
reporter.check_models(inf_conv.model, inf_swin.model)

activation = {}
def get_activation(name):
    def hook(model, input, output):
        if isinstance(output, (tuple, list)):
            activation[name] = output[-1].detach().cpu()
        else:
            activation[name] = output.detach().cpu()
    return hook

try:
    inf_swin.model.backbone.register_forward_hook(get_activation('backbone'))
except AttributeError:
    print("⚠️ Swin-T 백본을 찾을 수 없습니다.")

# ==========================================
# 4. 폴더 내 이미지 처리 시작
# ==========================================
# Use every image referenced by the validation JSON, including any other extension.
img_paths = reporter.image_paths
if not img_paths:
    print(f"❌ '{img_dir}' 경로에 이미지 파일이 없습니다!")
    exit()

print(f"📁 총 {len(img_paths)}장의 이미지를 발견했습니다. 앙상블 & 히트맵 추출을 시작합니다.\n")

def format_for_wbf(result, width, height, conf_thr=0.05):
    boxes, scores, labels = [], [], []
    for bbox, score, label in zip(result['bboxes'], result['scores'], result['labels']):
        if score < conf_thr: continue
        x1, y1, x2, y2 = bbox
        boxes.append([x1/width, y1/height, x2/width, y2/height])
        scores.append(score)
        labels.append(label)
    return boxes, scores, labels

for idx, img_path in enumerate(img_paths, 1):
    file_name = os.path.basename(img_path)
    name_only, ext = os.path.splitext(file_name)
    print(f"[{idx}/{len(img_paths)}] '{file_name}' 처리 중...")

    img = cv2.imread(img_path)
    if img is None:
        raise RuntimeError("Cannot read evaluation image: " + img_path)
    img_original = img.copy()
    h, w, _ = img.shape

    res_conv = inf_conv(img_path, show=False)['predictions'][0]
    res_swin = inf_swin(img_path, show=False)['predictions'][0]
    reporter.record_individual(img_path, w, h, res_conv, res_swin)

    # 히트맵 생성 (오직 색상만 입힘)
    heatmap_img = None
    if 'backbone' in activation:
        feat_map = activation['backbone'][0]
        heatmap_2d = compute_eigen_cam(feat_map)
        heatmap_resized = cv2.resize(heatmap_2d, (w, h))
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)

        # 원본 이미지(img_original) 위에 색상만 덮어씌움 (비율 4:6)
        heatmap_img = cv2.addWeighted(img_original, 0.4, heatmap_color, 0.6, 0)

    boxes1, scores1, labels1 = format_for_wbf(res_conv, w, h)
    boxes2, scores2, labels2 = format_for_wbf(res_swin, w, h)

    if not boxes1 and not boxes2:
        reporter.record_ensemble(img_path, [], [], [])
        print(f"  👉 불량 없음 (정상)")
        cv2.imwrite(os.path.join(save_dir, file_name), img)
        if heatmap_img is not None:
            cv2.imwrite(os.path.join(save_dir, f"{name_only}_EigenCAM{ext}"), heatmap_img)
        continue

    final_boxes, final_scores, final_labels = weighted_boxes_fusion(
        [boxes1, boxes2], [scores1, scores2], [labels1, labels2],
        weights=[2, 1], iou_thr=0.5, skip_box_thr=0.0001
    )
    final_boxes_pixel = final_boxes * [w, h, w, h]
    reporter.record_ensemble(img_path, final_boxes_pixel, final_scores, final_labels)

    # 🌟 수정된 부분: 오직 'img' 변수(바운딩 박스용 이미지)에만 네모를 그립니다!
    for box, score, label in zip(final_boxes_pixel, final_scores, final_labels):
        label_idx = int(label)
        class_name = CLASSES[label_idx]
        color = colors[label_idx % len(colors)]

        x1, y1, x2, y2 = map(int, box)

        # Prediction 이미지에만 박스와 텍스트 삽입
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        text = f'{class_name}: {score:.2f}'
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - text_h - 4), (x1 + text_w, y1), color, -1)
        cv2.putText(img, text, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # 최종 저장 (박스 있는 것과 없는 것 완전 분리)
    cv2.imwrite(os.path.join(save_dir, file_name), img) # Prediction (박스 O)
    if heatmap_img is not None:
        cv2.imwrite(os.path.join(save_dir, f"{name_only}_EigenCAM{ext}"), heatmap_img) # Heatmap (박스 X)

    print(f"  👉 불량 {len(final_boxes_pixel)}개 탐지 (박스와 히트맵 분리 저장 완료)")

reporter.finish()

print("\n🎉 모든 처리가 완벽하게 끝났습니다!")
print(f"📁 결과 확인: {os.path.abspath(save_dir)}")
