# -*- coding: utf-8 -*-
"""微塑料检测分析系统 · 图形界面（Tkinter）。

功能：
  · 5 个背景预设（中文标签 + 用途说明）
  · 置信度阈值滑块（拖动后自动重跑）
  · 单图分析 / 批量分析（整个文件夹）
  · 导出报告（Markdown + 颗粒明细 CSV）
  · 统计图表（类别 / 粒径 / 形态 柱状图）
  · 类别筛选（勾选只看某类）
  · 点击结果缩略图看大图（滚轮缩放）
  · 拖拽图片到窗口（需要 tkinterdnd2，可选）
  · 记住上次的预设 / 保存位置 / 阈值

运行：python gui.py
"""
import csv
import json
import os
import sys
import threading
import time
from collections import Counter

import cv2
from PIL import Image, ImageTk
from ultralytics import YOLO

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

BASE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "scripts"))
import analyze as A  # noqa: E402

# 打包后修正 analyze 的配置路径（__file__ 在 _MEIPASS 里）
A._CODE_DIR = BASE
A.CFG_PATH = os.path.join(BASE, "configs", "models.yaml")

try:
    from tkinterdnd2 import TkinterDnD, DND_FILES
    HAS_DND = True
except Exception:
    HAS_DND = False

# 预设：下拉框显示中文标签，旁边显示用途说明
PRESET_LABELS = {
    "sem": "SEM 电镜（常规）",
    "sem_dense": "SEM 电镜（颗粒密集）",
    "fluo": "荧光显微",
    "particle": "污水（只计数）",
    "shape": "形态分类",
}
LABEL_TO_KEY = {v: k for k, v in PRESET_LABELS.items()}

PRESET_HINTS = {
    "sem": "适用：扫描电镜图 → 识别 PP / PE / PS / PET 四类聚合物",
    "sem_dense": "适用：颗粒密集的电镜图 → 切块推理，召回更高（误检略增）",
    "fluo": "适用：尼罗红染色荧光图 → 识别 PP / PE / PS / PET",
    "particle": "适用：污水 / 生物质背景 → 只数颗粒，不分类型",
    "shape": "适用：想区分形态 → 球状 / 纤维 / 碎片 三类",
}

IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
CSV_FIELDS = ["image", "class", "conf", "w_px", "h_px", "long_px", "aspect", "shape", "size_bin"]


def app_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return BASE


SETTINGS_PATH = os.path.join(app_dir(), "gui_settings.json")


def load_settings():
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_settings(d):
    try:
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=1)
    except Exception:
        pass


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("微塑料检测分析系统")
        self.root.geometry("1200x820")
        self.settings = load_settings()
        self.cfg = A.load_cfg()
        self.model_cache = {}
        self.current_image = None
        self.last_result = None
        self.last_stats = None
        self.last_stats_text = ""
        self.last_out_path = None
        self.last_rows = []
        self.filter_vars = {}
        self.busy = False

        key = self.settings.get("preset", "sem")
        if key not in PRESET_LABELS:
            key = "sem"
        self.current_preset = tk.StringVar(value=PRESET_LABELS[key])
        self.save_dir_var = tk.StringVar(value=self.settings.get("save_dir") or self.default_out_dir())
        try:
            conf0 = float(self.settings.get("conf", 0.25))
        except Exception:
            conf0 = 0.25
        self.conf_var = tk.DoubleVar(value=conf0)

        self.build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ---------------- UI ----------------
    def build_ui(self):
        # 顶部：标题 + 预设
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill=tk.X)
        ttk.Label(top, text="微塑料检测分析系统", font=("Microsoft YaHei", 16, "bold")).pack(side=tk.LEFT)
        ttk.Label(top, text="   预设（按成像背景选）：").pack(side=tk.LEFT)
        combo = ttk.Combobox(top, textvariable=self.current_preset,
                             values=list(PRESET_LABELS.values()), state="readonly", width=18)
        combo.pack(side=tk.LEFT)
        combo.bind("<<ComboboxSelected>>", self.on_preset_label)

        # 预设用途说明
        self.preset_desc = ttk.Label(self.root, text="", foreground="#1a3a7a",
                                     font=("Microsoft YaHei", 11, "bold"), padding=(12, 2))
        self.preset_desc.pack(fill=tk.X)
        self.update_preset_desc()

        # 按钮行
        btns = ttk.Frame(self.root, padding=(10, 4))
        btns.pack(fill=tk.X)
        ttk.Button(btns, text="选择图片…", command=self.choose_image).pack(side=tk.LEFT)
        ttk.Button(btns, text="开始分析", command=self.start_analysis).pack(side=tk.LEFT, padx=6)
        ttk.Button(btns, text="批量分析…", command=self.choose_batch).pack(side=tk.LEFT)
        ttk.Button(btns, text="导出报告", command=self.export_report).pack(side=tk.LEFT, padx=6)
        ttk.Button(btns, text="统计图表", command=self.show_charts).pack(side=tk.LEFT)
        self.status = ttk.Label(btns, text="就绪", foreground="#666")
        self.status.pack(side=tk.LEFT, padx=10)
        self.hint_label = ttk.Label(self.root, text="提示：可把图片直接拖进窗口（需 tkinterdnd2）" if HAS_DND else "",
                                    foreground="#888", padding=(12, 0))
        self.hint_label.pack(fill=tk.X)

        # 保存位置
        outrow = ttk.Frame(self.root, padding=(10, 2))
        outrow.pack(fill=tk.X)
        ttk.Label(outrow, text="保存位置：").pack(side=tk.LEFT)
        ttk.Entry(outrow, textvariable=self.save_dir_var, width=70).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(outrow, text="更改位置…", command=self.choose_save_dir).pack(side=tk.LEFT, padx=6)

        # 置信度阈值
        confrow = ttk.Frame(self.root, padding=(10, 2))
        confrow.pack(fill=tk.X)
        ttk.Label(confrow, text="置信度阈值：").pack(side=tk.LEFT)
        self.conf_scale = ttk.Scale(confrow, from_=0.05, to=0.95, variable=self.conf_var,
                                    orient="horizontal", length=260, command=self.on_conf_change)
        self.conf_scale.pack(side=tk.LEFT)
        self.conf_scale.bind("<ButtonRelease-1>", self.on_conf_release)
        self.conf_label = ttk.Label(confrow, text="%.2f" % self.conf_var.get(), width=6)
        self.conf_label.pack(side=tk.LEFT, padx=6)
        ttk.Label(confrow, text="（越低检得越多、误检越多；拖动后自动重跑）", foreground="#888").pack(side=tk.LEFT)

        # 主区
        main = ttk.Frame(self.root, padding=10)
        main.pack(fill=tk.BOTH, expand=True)

        left = ttk.LabelFrame(main, text="原图", padding=6)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.orig_label = ttk.Label(left, text="（选择图片后显示）")
        self.orig_label.pack(fill=tk.BOTH, expand=True)

        mid = ttk.LabelFrame(main, text="检测结果（点击可看大图）", padding=6)
        mid.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=8)
        self.result_label = ttk.Label(mid, text="（等待分析）", cursor="hand2")
        self.result_label.pack(fill=tk.BOTH, expand=True)
        self.result_label.bind("<Button-1>", self.show_big_image)

        right = ttk.LabelFrame(main, text="统计", padding=6, width=320)
        right.pack(side=tk.LEFT, fill=tk.Y)
        right.pack_propagate(False)
        self.stats_text = tk.Text(right, width=36, height=22, font=("Microsoft YaHei", 10), wrap=tk.WORD)
        self.stats_text.pack(fill=tk.BOTH, expand=True)
        self.stats_text.insert(tk.END, "选择图片并点击「开始分析」")
        self.stats_text.configure(state=tk.DISABLED)
        self.filter_frame = ttk.LabelFrame(right, text="类别筛选", padding=4)
        self.filter_frame.pack(fill=tk.X, pady=(4, 0))

        # 拖拽注册
        if HAS_DND:
            try:
                for w in (self.root, main, self.orig_label, self.result_label):
                    w.drop_target_register(DND_FILES)
                    w.dnd_bind("<<Drop>>", self.on_drop)
            except Exception:
                pass

    # ---------------- 事件 ----------------
    def on_preset_label(self, event=None):
        self.update_preset_desc()
        self.persist()

    def current_key(self):
        return LABEL_TO_KEY.get(self.current_preset.get(), self.current_preset.get())

    def update_preset_desc(self):
        key = self.current_key()
        hint = PRESET_HINTS.get(key, "")
        cfg_desc = self.cfg["presets"].get(key, {}).get("desc", "")
        self.preset_desc.configure(text="  " + hint + ("（" + cfg_desc + "）" if cfg_desc else ""))

    def persist(self):
        save_settings({"preset": self.current_key(),
                       "save_dir": self.save_dir_var.get(),
                       "conf": round(float(self.conf_var.get()), 2)})

    def on_close(self):
        self.persist()
        self.root.destroy()

    def choose_save_dir(self):
        d = filedialog.askdirectory(title="选择标注图保存位置",
                                     initialdir=self.save_dir_var.get() or self.default_out_dir())
        if d:
            self.save_dir_var.set(d)
            self.persist()

    def default_out_dir(self):
        if getattr(sys, "frozen", False):
            return os.path.join(os.path.dirname(sys.executable), "results", "gui")
        return os.path.join(BASE, "results", "gui")

    def out_dir(self):
        d = self.save_dir_var.get().strip()
        return d if d else self.default_out_dir()

    def on_conf_change(self, v=None):
        self.conf_label.configure(text="%.2f" % self.conf_var.get())

    def on_conf_release(self, event=None):
        self.conf_label.configure(text="%.2f" % self.conf_var.get())
        self.persist()
        if self.last_result is not None and not self.busy:
            self.start_analysis(silent=True)

    def choose_image(self):
        path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("图片", "*.png *.jpg *.jpeg *.tif *.tiff"), ("所有文件", "*.*")],
        )
        if path:
            self.set_image(path)

    def set_image(self, path):
        if not os.path.isfile(path):
            return
        self.current_image = path
        self.last_out_path = None
        self.last_result = None
        self.last_stats = None
        self.last_rows = []
        self.clear_filter()
        img = Image.open(path)
        img.thumbnail((420, 420))
        self.orig_photo = ImageTk.PhotoImage(img)
        self.orig_label.configure(image=self.orig_photo, text="")
        self.result_label.configure(image="", text="（等待分析）")
        self.set_stats("已选择图片：\n%s\n\n点击「开始分析」" % os.path.basename(path))
        self.status.configure(text="已选择：" + os.path.basename(path))

    def on_drop(self, event):
        data = event.data
        if data.startswith("{"):
            end = data.find("}")
            path = data[1:end]
        else:
            path = data.strip().split()[0] if data.strip() else ""
        if os.path.isfile(path) and path.lower().endswith(IMG_EXT):
            self.set_image(path)

    def set_stats(self, text):
        self.stats_text.configure(state=tk.NORMAL)
        self.stats_text.delete("1.0", tk.END)
        self.stats_text.insert(tk.END, text)
        self.stats_text.configure(state=tk.DISABLED)

    def clear_filter(self):
        for w in self.filter_frame.winfo_children():
            w.destroy()
        self.filter_vars = {}

    def start_analysis(self, silent=False):
        if self.busy:
            return
        if not self.current_image:
            if not silent:
                messagebox.showinfo("提示", "请先选择一张图片")
            return
        self.busy = True
        if not silent:
            self.status.configure(text="分析中…")
        threading.Thread(target=self.run_analysis, args=(silent,), daemon=True).start()

    # ---------------- 推理 ----------------
    def _load_model(self, key):
        model = self.model_cache.get(key)
        if model is None:
            preset = self.cfg["presets"][key]
            weights = os.path.join(BASE, preset["weights"])
            if not os.path.exists(weights):
                raise FileNotFoundError("模型不存在: " + weights)
            model = YOLO(weights)
            self.model_cache[key] = model
        return model

    def run_analysis(self, silent=False):
        try:
            key = self.current_key()
            preset = self.cfg["presets"][key]
            model = self._load_model(key)
            img_path = self.current_image
            conf = float(self.conf_var.get())
            boxes, confs, classes = A.infer(model, img_path, preset, conf=conf)
            names = model.names
            self.root.after(0, lambda: self._render_and_show(
                img_path, boxes, confs, classes, names, silent))
        except Exception as e:
            self.root.after(0, lambda: self.show_error(str(e)))

    def _rows_from(self, boxes, confs, classes, names, img_path):
        rows = []
        shape_rules = self.cfg.get("shape_rules", {})
        size_bins = self.cfg.get("size_bins", [])
        for (x1, y1, x2, y2), c, cl in zip(boxes, confs, classes):
            w, h = x2 - x1, y2 - y1
            long_side, short_side = max(w, h), min(w, h)
            ratio = long_side / short_side if short_side > 0 else 0
            rows.append({
                "image": os.path.basename(img_path),
                "class": names[int(cl)],
                "conf": round(float(c), 3),
                "w_px": round(w, 1), "h_px": round(h, 1), "long_px": round(long_side, 1),
                "aspect": round(ratio, 2),
                "shape": A.shape_of(ratio, shape_rules),
                "size_bin": A.size_bin_of(long_side, size_bins),
            })
        return rows

    def _draw(self, img_path, boxes, confs, classes, names, show=None):
        img = cv2.imread(img_path)
        present = set()
        for (x1, y1, x2, y2), c, cl in zip(boxes, confs, classes):
            cl = int(cl)
            if show is not None and cl not in show:
                continue
            present.add(cl)
            color = A.COLORS[cl % len(A.COLORS)]
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 1)
        return A.draw_legend(img, names, present)

    def _stats_from(self, boxes, confs, classes, names, show=None):
        shape_rules = self.cfg.get("shape_rules", {})
        size_bins = self.cfg.get("size_bins", [])
        cls_cnt, shape_cnt, size_cnt = Counter(), Counter(), Counter()
        cmax = 0.0
        for (x1, y1, x2, y2), c, cl in zip(boxes, confs, classes):
            cl = int(cl)
            if show is not None and cl not in show:
                continue
            w, h = x2 - x1, y2 - y1
            long_side, short_side = max(w, h), min(w, h)
            ratio = long_side / short_side if short_side > 0 else 0
            cls_cnt[names[cl]] += 1
            shape_cnt[A.shape_of(ratio, shape_rules)] += 1
            size_cnt[A.size_bin_of(long_side, size_bins)] += 1
            cmax += float(c)
        return cls_cnt, shape_cnt, size_cnt, cmax

    def _render_and_show(self, img_path, boxes, confs, classes, names, silent):
        try:
            self.last_result = {"img_path": img_path, "boxes": boxes, "confs": confs,
                                "classes": classes, "names": names}
            self.last_rows = self._rows_from(boxes, confs, classes, names, img_path)
            self._build_filter(names, classes)
            self._render_current(silent)
        except Exception as e:
            self.show_error(str(e))

    def _build_filter(self, names, classes):
        self.clear_filter()
        for cid in sorted(set(int(c) for c in classes)):
            var = tk.BooleanVar(value=True)
            cb = ttk.Checkbutton(self.filter_frame, text=str(names[cid]), variable=var,
                                 command=self.on_filter_change)
            cb.pack(side=tk.LEFT, padx=4)
            self.filter_vars[cid] = var

    def on_filter_change(self):
        if self.last_result is not None and not self.busy:
            self._render_current(silent=True)

    def _render_current(self, silent=False):
        r = self.last_result
        if not r:
            return
        names = r["names"]; classes = r["classes"]; boxes = r["boxes"]; confs = r["confs"]
        show = set(cid for cid, v in self.filter_vars.items() if v.get())
        img = self._draw(r["img_path"], boxes, confs, classes, names, show=show)
        out_dir = self.out_dir()
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "annotated_" + os.path.basename(r["img_path"]))
        cv2.imwrite(out_path, img)
        self.last_out_path = out_path

        cls_cnt, shape_cnt, size_cnt, cmax = self._stats_from(boxes, confs, classes, names, show=show)
        total = sum(cls_cnt.values())
        self.last_stats = {"cls": dict(cls_cnt), "shape": dict(shape_cnt),
                           "size": dict(size_cnt), "total": total}

        lines = ["标注图已保存至：", out_path, "", "-" * 28,
                 "检测颗粒总数：%d" % total, "", "【类别构成】"]
        for k, v in cls_cnt.most_common():
            lines.append("  %-6s %d" % (k, v))
        lines.append("")
        lines.append("【粒径分布】")
        for _, _, label in self.cfg.get("size_bins", []):
            lines.append("  %-14s %d" % (label, size_cnt.get(label, 0)))
        lines.append("")
        lines.append("【形态构成】")
        for k, v in shape_cnt.most_common():
            lines.append("  %-4s %d" % (k, v))
        lines.append("")
        lines.append("置信度均值：%.3f" % (cmax / total if total else 0))

        text = "\n".join(lines)
        self.last_stats_text = text
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        pil.thumbnail((420, 420))
        self.result_photo = ImageTk.PhotoImage(pil)
        self.result_label.configure(image=self.result_photo, text="")
        self.set_stats(text)
        self.status.configure(text="分析完成，标注图已保存至：" + out_path)
        self.busy = False
        if not silent:
            messagebox.showinfo("分析完成", "标注图已保存至：\n" + out_path
                                + "\n\n点击「检测结果」图片可查看大图\n可用「类别筛选」勾选要显示的类别")

    def show_big_image(self, event=None):
        path = self.last_out_path
        if not path or not os.path.exists(path):
            messagebox.showinfo("提示", "请先分析一张图片")
            return
        win = tk.Toplevel(self.root)
        win.title("检测结果 - " + os.path.basename(path) + "（滚轮缩放）")
        win.geometry("1000x760")
        canvas = tk.Canvas(win, bg="#1a1a1a", highlightthickness=0)
        canvas.pack(fill=tk.BOTH, expand=True)
        img0 = Image.open(path)
        state = {"scale": min(1.0, 980.0 / img0.width, 720.0 / img0.height), "photo": None}

        def redraw():
            img = Image.open(path)
            w = max(1, int(img.width * state["scale"]))
            h = max(1, int(img.height * state["scale"]))
            img = img.resize((w, h), Image.LANCZOS)
            state["photo"] = ImageTk.PhotoImage(img)
            canvas.delete("all")
            canvas.create_image(0, 0, anchor="nw", image=state["photo"])
            canvas.config(scrollregion=(0, 0, w, h))

        def zoom(e):
            step = 0.15 if getattr(e, "delta", 0) > 0 else -0.15
            state["scale"] = max(0.2, min(6.0, state["scale"] + step))
            redraw()

        canvas.bind("<MouseWheel>", zoom)
        redraw()

    # ---------------- 批量分析 ----------------
    def choose_batch(self):
        if self.busy:
            return
        d = filedialog.askdirectory(title="选择要批量分析的图片文件夹")
        if not d:
            return
        imgs = [os.path.join(d, f) for f in sorted(os.listdir(d))
                if f.lower().endswith(IMG_EXT)]
        if not imgs:
            messagebox.showinfo("提示", "该文件夹里没有图片")
            return
        self.busy = True
        self.status.configure(text="批量分析中…")
        self.set_stats("批量分析中…\n共 %d 张，请稍候" % len(imgs))
        threading.Thread(target=self.run_batch, args=(imgs,), daemon=True).start()

    def run_batch(self, imgs):
        try:
            key = self.current_key()
            preset = self.cfg["presets"][key]
            model = self._load_model(key)
            names = model.names
            conf = float(self.conf_var.get())
            out_dir = self.out_dir()
            os.makedirs(out_dir, exist_ok=True)
            all_rows = []
            total_cls = Counter()
            for i, p in enumerate(imgs):
                self.root.after(0, lambda i=i, n=len(imgs):
                                self.status.configure(text="批量分析 %d/%d" % (i + 1, n)))
                boxes, confs, classes = A.infer(model, p, preset, conf=conf)
                img = self._draw(p, boxes, confs, classes, names)
                cv2.imwrite(os.path.join(out_dir, "annotated_" + os.path.basename(p)), img)
                rows = self._rows_from(boxes, confs, classes, names, p)
                all_rows.extend(rows)
                for r in rows:
                    total_cls[r["class"]] += 1
            csv_path = os.path.join(out_dir, "batch_detections.csv")
            self._write_csv(all_rows, csv_path)
            lines = ["批量分析完成", "图片数：%d" % len(imgs), "颗粒总数：%d" % len(all_rows),
                     "", "【类别构成】"]
            for k, v in total_cls.most_common():
                lines.append("  %-6s %d" % (k, v))
            lines += ["", "标注图目录：", out_dir, "汇总明细：", csv_path]
            text = "\n".join(lines)
            self.root.after(0, lambda: self._show_batch_result(text, csv_path))
        except Exception as e:
            self.root.after(0, lambda: self.show_error(str(e)))

    def _show_batch_result(self, text, csv_path):
        self.set_stats(text)
        self.status.configure(text="批量分析完成")
        self.busy = False
        messagebox.showinfo("批量分析完成", "汇总明细已保存至：\n" + csv_path)

    # ---------------- 导出 ----------------
    def _write_csv(self, rows, path):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(rows)

    def export_report(self):
        if not self.last_stats_text:
            messagebox.showinfo("提示", "请先分析一张图片")
            return
        path = filedialog.asksaveasfilename(
            title="导出报告", defaultextension=".md", initialfile="report.md",
            filetypes=[("Markdown", "*.md"), ("文本", "*.txt"), ("所有文件", "*.*")])
        if not path:
            return
        content = "# 微塑料检测报告\n\n时间：%s\n\n%s\n" % (
            time.strftime("%Y-%m-%d %H:%M:%S"), self.last_stats_text)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        csv_path = ""
        if self.last_rows:
            csv_path = os.path.splitext(path)[0] + ".csv"
            self._write_csv(self.last_rows, csv_path)
        messagebox.showinfo("导出成功", "报告：\n%s\n%s" % (
            path, ("颗粒明细：\n" + csv_path) if csv_path else ""))

    # ---------------- 图表 ----------------
    def show_charts(self):
        s = self.last_stats
        if not s:
            messagebox.showinfo("提示", "请先分析一张图片")
            return
        win = tk.Toplevel(self.root)
        win.title("统计图表")
        win.geometry("880x680")
        c = tk.Canvas(win, bg="white", highlightthickness=0)
        c.pack(fill=tk.BOTH, expand=True)
        sections = [("类别构成", list(s["cls"].items())),
                    ("粒径分布", [(lbl, s["size"].get(lbl, 0)) for _, _, lbl in self.cfg.get("size_bins", [])]),
                    ("形态构成", list(s["shape"].items()))]
        y = 24
        for title, items in sections:
            c.create_text(40, y, anchor="nw", text=title, font=("Microsoft YaHei", 13, "bold"),
                          fill="#1a3a7a")
            y += 38
            total = max(1, sum(v for _, v in items))
            vmax = max([v for _, v in items] or [1]) or 1
            for name, val in items:
                c.create_text(200, y + 10, anchor="e", text=str(name),
                              font=("Microsoft YaHei", 11))
                bw = int(400 * val / vmax)
                c.create_rectangle(210, y, 210 + bw, y + 20, fill="#1a3a7a", outline="")
                c.create_text(210 + bw + 10, y + 10, anchor="w",
                              text="%d（%.1f%%）" % (val, 100.0 * val / total),
                              font=("Microsoft YaHei", 10))
                y += 32
            y += 18

    # ---------------- 错误 ----------------
    def show_error(self, msg):
        self.busy = False
        self.status.configure(text="出错")
        messagebox.showerror("错误", msg)


def main():
    if HAS_DND:
        root = TkinterDnD.Tk()
    else:
        root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
