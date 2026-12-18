# 微塑料计算机视觉检测系统（Microplastics CV Detection）

基于 **YOLO11n** 的微塑料显微图像目标检测程序：输入一张显微图像，输出每个颗粒的位置与类别，以及颗粒总数、类别构成、粒径分布、形态构成，并生成标注图与 CSV 明细。

程序内置 **5 个场景预设**，按成像背景选择对应的模型：

| 预设代码 | 适用图像 | 输出类别 | 参考指标 |
|---|---|---|---|
| `sem` | 扫描电镜（常规） | PP / PE / PS / PET | mAP50 0.697 |
| `sem_dense` | 扫描电镜（颗粒密集，切块推理） | PP / PE / PS / PET | recall 0.700 |
| `fluo` | 尼罗红荧光显微 | PP / PE / PS / PET | mAP50 0.942 |
| `particle` | 污水 / 生物质背景 | 颗粒（只计数） | mAP50 0.893 |
| `shape` | 形态分类 | 球状 / 纤维 / 碎片 | mAP50 0.818 |

## 功能

- **命令行**：一张图或一个文件夹（批量），输出标注图 + CSV 明细 + 统计汇总
- **图形界面**（Tkinter）：选图 / 拖拽、预设选择、置信度阈值滑块、类别筛选、统计图表、导出报告、批量分析、点击查看大图、自定义保存位置
- **Windows 可执行程序**：Releases 中的 `微塑料检测系统_GUI程序.zip`，解压后双击即可使用（**无需安装 Python**）

## 使用

### 方式一：Windows 可执行程序（无需安装 Python）

1. 下载 Releases 中的 `微塑料检测系统_GUI程序.zip`，解压到一个有写入权限的文件夹（如桌面）
2. 双击文件夹里的 `微塑料检测系统.exe` 即可

详细操作见 [docs/图形界面使用说明.md](docs/图形界面使用说明.md)。

### 方式二：从源码运行（需要 Python 3.9+）

```bash
pip install -r requirements.txt
```

（CPU 即可推理，不需要 GPU。）

#### 命令行

```bash
python scripts/analyze.py --preset sem --source 你的图片路径
```

| 参数 | 说明 |
|---|---|
| `--preset` | `sem` / `sem_dense` / `fluo` / `particle` / `shape` |
| `--source` | 一张图，或一个文件夹（批量） |
| `--out` | 结果目录（默认 `results/analyze`） |
| `--report` | 额外生成 Markdown 报告 |

输出目录包含：`annotated/`（标注图，图片下方带颜色图例）、`detections.csv`（逐颗粒明细）、`summary.txt`（统计汇总）。

#### 图形界面

```bash
python gui.py
```

命令行说明见 [docs/使用说明.md](docs/使用说明.md)。

## 目录结构

```
microplastics-cv/
├── gui.py                     图形界面（Tkinter）
├── scripts/analyze.py         主程序（命令行入口）
├── configs/models.yaml        5 个场景预设（模型路径、分辨率、tiling 参数）
├── runs/                      模型权重
│   ├── mina_pe1280/weights/best.pt        SEM（4 类聚合物）
│   ├── rm_fluo/weights/best.pt            荧光（3 类聚合物）
│   ├── shape/weights/best.pt              形态（球状/纤维/碎片）
│   └── tudipb_finetune/weights/best.pt    污水（单类颗粒）
├── docs/
│   ├── 使用说明.md
│   └── 图形界面使用说明.md
├── requirements.txt
├── README.md
└── LICENSE
```

## 数据来源与致谢

程序所用模型基于以下公开数据集训练，数据未包含在本仓库中，请按链接自行获取：

| 数据集 | 来源 | 许可 |
|---|---|---|
| MiNa（SEM，4 类聚合物） | Zenodo: [10.5281/zenodo.23627020](https://doi.org/10.5281/zenodo.23627020) | CC BY 4.0 |
| Microplastics_SEM（SEM，形态） | Mendeley: [10.17632/z6459vntbr.3](https://doi.org/10.17632/z6459vntbr.3) | CC BY 4.0 |
| dataset_microplastic（荧光） | <https://github.com/sombsuk/dataset_microplastic> | CC BY-NC-ND 4.0 |
| TUD-IPB（明场污水） | Zenodo: [10.5281/zenodo.13374998](https://doi.org/10.5281/zenodo.13374998) | CC BY 4.0 |

## 局限说明

- 模型只在训练过的成像域内可靠；**未训练过的新成像方式不要直接使用**。
- 结果应作为**辅助人工**的工具（候选框与初筛），不能替代法规级定量结论，也不能确证聚合物类型（后者需 FTIR / 拉曼光谱）。

## License

MIT，见 [LICENSE](LICENSE)。
