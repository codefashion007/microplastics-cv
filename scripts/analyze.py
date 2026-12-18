# -*- coding: utf-8 -*-
"""微塑料显微图像分析系统。

功能：
    1. 按场景预设自动选择模型（SEM / 高精度 / 密集 / 仅计数）
    2. 检测 + 分类（PP/PE/PS/PET）
    3. 粒径分档统计
    4. 形态推断（纤维 / 碎片 / 颗粒）
    5. 输出标注图、明细 CSV、汇总、Markdown 报告

用法：
    # 常规 SEM
    python scripts/analyze.py --preset sem --source data/mina/images/val --report

    # 密集颗粒（切块推理）
    python scripts/analyze.py --preset sem_dense --source data/mina/images/val --report
"""
import argparse
import csv
import glob
import os
from collections import Counter

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG_PATH = os.path.join(_CODE_DIR, "configs", "models.yaml")
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
COLORS = [(0, 200, 0), (255, 0, 0), (0, 165, 255), (255, 0, 255)]


def draw_legend(img, names, present_ids):
    """在图片下方加一条白色底栏画图例（不遮挡原图）。返回新图。"""
    ids = sorted(int(i) for i in present_ids)
    if not ids:
        return img
    import numpy as np
    h, w = img.shape[:2]
    bar_h = 36
    canvas = np.full((h + bar_h, w, 3), 255, np.uint8)
    canvas[:h] = img
    x = 12
    for cid in ids:
        color = COLORS[int(cid) % len(COLORS)]
        label = str(names[int(cid)])
        cv2.rectangle(canvas, (x, h + 9), (x + 16, h + 25), color, -1)
        cv2.putText(canvas, label, (x + 22, h + 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
        x += 22 + tw + 18
    return canvas


def load_cfg():
    with open(CFG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect(source):
    if os.path.isdir(source):
        return sorted(p for p in glob.glob(os.path.join(source, "*")) if p.lower().endswith(IMG_EXT))
    if os.path.isfile(source):
        return [source]
    raise SystemExit("找不到输入: %s" % source)


def nms_np(boxes, scores, thr=0.5):
    if not boxes:
        return []
    b = np.array(boxes, np.float32)
    s = np.array(scores, np.float32)
    order = s.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(b[i, 0], b[rest, 0]); yy1 = np.maximum(b[i, 1], b[rest, 1])
        xx2 = np.minimum(b[i, 2], b[rest, 2]); yy2 = np.minimum(b[i, 3], b[rest, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        ai = (b[i, 2] - b[i, 0]) * (b[i, 3] - b[i, 1])
        ar = (b[rest, 2] - b[rest, 0]) * (b[rest, 3] - b[rest, 1])
        iou = inter / (ai + ar - inter + 1e-9)
        order = rest[np.where(iou <= thr)[0]]
    return keep


def infer(model, img_path, preset, conf=None):
    if conf is None:
        conf = preset.get("conf", 0.25)
    if preset.get("tiling"):
        img = cv2.imread(img_path)
        H, W = img.shape[:2]
        tile = preset.get("tile", 640)
        stride = max(1, int(tile * (1 - preset.get("overlap", 0.3))))
        boxes, confs, classes = [], [], []
        for y0 in range(0, max(1, H - tile // 2), stride):
            for x0 in range(0, max(1, W - tile // 2), stride):
                patch = img[y0:y0 + tile, x0:x0 + tile]
                if patch.shape[0] < 32 or patch.shape[1] < 32:
                    continue
                r = model.predict(patch, conf=conf, imgsz=tile, verbose=False)[0]
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                for b, c, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                    r.boxes.cls.cpu().numpy().astype(int)):
                    boxes.append([b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0])
                    confs.append(float(c)); classes.append(int(cl))
        if not boxes:
            return [], [], []
        keep = nms_np(boxes, confs, 0.5)
        return ([boxes[i] for i in keep], [confs[i] for i in keep], [classes[i] for i in keep])
    r = model.predict(img_path, conf=conf, imgsz=preset.get("imgsz", 1280), verbose=False)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return [], [], []
    return (r.boxes.xyxy.cpu().numpy().tolist(),
            r.boxes.conf.cpu().numpy().tolist(),
            r.boxes.cls.cpu().numpy().astype(int).tolist())


def shape_of(ratio, rules):
    if ratio >= rules.get("fiber", 3.0):
        return "纤维"
    if ratio >= rules.get("fragment", 1.5):
        return "碎片"
    return "颗粒"


def size_bin_of(long_side, bins):
    for lo, hi, label in bins:
        if lo <= long_side < hi:
            return label
    return bins[-1][2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="sem")
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="results/analyze")
    ap.add_argument("--report", action="store_true", help="生成 Markdown 报告")
    a = ap.parse_args()

    cfg = load_cfg()
    if a.preset not in cfg["presets"]:
        raise SystemExit("未知 preset: %s（可选: %s）" % (a.preset, ", ".join(cfg["presets"])))
    preset = cfg["presets"][a.preset]
    size_bins = cfg.get("size_bins", [])
    shape_rules = cfg.get("shape_rules", {})

    weights = os.path.join(_CODE_DIR, preset["weights"])
    if not os.path.exists(weights):
        raise SystemExit("模型不存在: %s" % weights)
    model = YOLO(weights)
    names = model.names

    imgs = collect(a.source)
    if not imgs:
        raise SystemExit("目录中没有图片")

    ann_dir = os.path.join(a.out, "annotated")
    os.makedirs(ann_dir, exist_ok=True)

    rows = []
    cls_cnt = Counter()
    size_cnt = Counter()
    shape_cnt = Counter()

    for p in imgs:
        boxes, confs, classes = infer(model, p, preset)
        img = cv2.imread(p)
        present = set()
        for (x1, y1, x2, y2), c, cl in zip(boxes, confs, classes):
            present.add(int(cl))
            w = x2 - x1
            h = y2 - y1
            long_side = max(w, h)
            short_side = min(w, h)
            ratio = long_side / short_side if short_side > 0 else 0
            cls_name = names[int(cl)]
            shape = shape_of(ratio, shape_rules)
            sbin = size_bin_of(long_side, size_bins)
            cls_cnt[cls_name] += 1
            size_cnt[sbin] += 1
            shape_cnt[shape] += 1
            rows.append({
                "image": os.path.basename(p), "class": cls_name, "conf": round(c, 3),
                "w_px": round(w, 1), "h_px": round(h, 1), "long_px": round(long_side, 1),
                "aspect": round(ratio, 2), "shape": shape, "size_bin": sbin,
            })
            color = COLORS[int(cl) % len(COLORS)]
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 1)
        img = draw_legend(img, names, present)
        cv2.imwrite(os.path.join(ann_dir, os.path.basename(p)), img)

    # CSV
    csv_path = os.path.join(a.out, "detections.csv")
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    n = len(rows)
    lines = [
        "# 微塑料检测分析",
        "",
        "- 场景预设: %s（%s）" % (a.preset, preset.get("desc", "")),
        "- 图片数: %d" % len(imgs),
        "- 检测颗粒总数: %d" % n,
        "",
        "## 类别构成",
        "",
    ]
    for k, v in cls_cnt.most_common():
        pct = v / n * 100 if n else 0
        lines.append("- %s: %d（%.1f%%）" % (k, v, pct))
    lines += ["", "## 粒径分布", ""]
    for _, _, label in size_bins:
        v = size_cnt.get(label, 0)
        pct = v / n * 100 if n else 0
        lines.append("- %s: %d（%.1f%%）" % (label, v, pct))
    lines += ["", "## 形态构成", ""]
    for k, v in shape_cnt.most_common():
        pct = v / n * 100 if n else 0
        lines.append("- %s: %d（%.1f%%）" % (k, v, pct))
    lines += ["", "## 产物", "",
              "- 标注图: %s" % ann_dir,
              "- 明细: %s" % csv_path]
    text = "\n".join(lines) + "\n"
    open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8").write(text)
    if a.report:
        open(os.path.join(a.out, "report.md"), "w", encoding="utf-8").write(text)

    print(text)


if __name__ == "__main__":
    main()
