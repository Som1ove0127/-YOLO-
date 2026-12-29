# gc_kitchen_annotation v6 数据集入库审计

2026-12-29 复核新增可复现哈希实现和来源分组报告，见 `火焰数据复核与跨来源评估.md` 及 `evidence/flame_group_audit.json`。本文件保留早期历史计数，本轮明确实现的 pHash 计数与旧记录不同，均显示大量跨集近似图像。旧划分整体降为开发用途，候选重训不再用其 valid/test 做独立评估。

审计日期：2026-12-28
来源：Roboflow Universe，`sojib-ldk6u/gc_kitchen_annotation`，版本 v6
来源页面：https://universe.roboflow.com/sojib-ldk6u/gc_kitchen_annotation/dataset/6
导出格式：YOLOv8
页面及导出包标注许可：CC BY 4.0
原始压缩包：`data/incoming/gc_kitchen_annotation.v6-version_six.yolov8.zip`
解压目录：`data/raw/gc_kitchen_annotation_v6_yolov8/`

## 数据清点

| 划分 | 图片 | 标签文件 | 标注对象数 | `gas-stove-flame` | `flame-under-pot` | `flame-reflection` | `no-flame` |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 5,010 | 5,010 | 19,836 | 6,145 | 4,587 | 4,139 | 4,965 |
| valid | 223 | 223 | 845 | 294 | 187 | 175 | 189 |
| test | 113 | 113 | 418 | 149 | 88 | 88 | 93 |
| 合计 | 5,346 | 5,346 | 21,099 | 6,588 | 4,862 | 4,402 | 5,247 |

类别序号按导出 `data.yaml` 为 0 `flame-reflection`、1 `flame-under-pot`、2 `gas-stove-flame`、3 `no-flame`。三个划分的每张图片均有同名标签文件。ZIP CRC 检查通过，所有图片均可解码，抽查全量 YOLO 标签后没有发现非五字段行、越界类别、归一化坐标越界或宽高非正值。没有空标签文件或多余标签文件。

## 关键风险：相邻或近似图像跨划分

SHA-256 检查没有发现跨划分的完全相同文件。感知哈希检查却显示大量近似图片跨越 train、valid、test。以 64 位 pHash 的汉明距离不大于 8 作为近似筛查阈值，对每张较小划分图片寻找另一划分最近邻，结果如下：

| 比较 | 较小划分图片数 | 最近邻距离 ≤ 2 的图片数 | 最近邻距离 ≤ 8 的图片数 |
|---|---:|---:|---:|
| train 对 valid | 223 | 115 | 209 |
| train 对 test | 113 | 57 | 106 |
| valid 对 test | 113 | 39 | 96 |

该哈希方法用于发现风险，不能单独证明每一对都是同一原图或增强副本。人工查看的近邻文件名可见 `DSC_4793`、`DSC_4800`、`DSC_4808` 等连续编号的厨房拍摄图像被分配到不同划分。导出说明还写明训练样本生成了 3 份增强输出。综合这些证据，现成 test 划分存在明显的场景/连续帧相似性泄漏风险，不能直接当作独立场景泛化测试集，也不应据此宣称可靠的泛化性能。

## 代表性图像抽查

抽样检查表：`outputs/gc_kitchen_v6_sample_audit.png`。图中样本主要是商业厨房的多灶台/炒锅场景，能看到明火、锅下火焰与无火灶位。它比泛化火灾图片集更贴近灶具火焰识别。样本也揭示了域差异：当前项目摄像头和目标厨房布置未必与该场景一致，需另建独立现场测试集。`no-flame` 的标注表现为灶位/燃烧器位置上的对象框，后续应明确该类别是无火灶位的目标检测标注，不能误解为普通背景负样本。

## 对本项目的使用决定

1. 保留原始 ZIP 和解压结果，不改写源文件。
2. 将它作为厨房灶火检测的候选训练/预训练数据，先做小规模训练和误检分析。
3. `flame-reflection` 不合并进火焰正类，而作为独立混淆类保留。当前转换脚本把 `gas-stove-flame` 和 `flame-under-pot` 映射到 `flame`，其余两类分别保留为 `flame-reflection`、`no-flame`。
4. `no-flame` 是灶位上的无火状态对象，不等同于普通背景负样本或干烧标签。转换脚本逐图保留映射决策并生成本地 manifest，不能据此推断锅具无水。
5. 该数据集没有人体在位类别，也没有空锅、无水、温度、持续无人或真实干烧标签。它不能单独支撑干烧识别或无人值守风险判定的实验结论。
6. 由于现有划分的近邻泄漏风险，主结果应使用按独立录制日期/场景整理的项目自采测试集。若尚无安全自采集数据，论文中明确限定结论为数据集内检测实验，并将泛化评估列为未验证。
7. 不改写官方拆分来制造看似独立的测试集。后续若重切分，应尽量按原始采集序列/场景分组，并保留来源映射和处理脚本。

## 复现方式

在项目根目录运行：

```powershell
.\.venv\Scripts\python.exe -c "import zipfile; p='data/incoming/gc_kitchen_annotation.v6-version_six.yolov8.zip'; z=zipfile.ZipFile(p); print(len(z.namelist()), z.testzip())"
```

本次得到 10,697 个 ZIP 条目，`testzip()` 返回 `None`。图像/标签配对、标签字段/坐标和 SHA-256/pHash 检查通过本地脚本对解压目录完成。该审计记录不等同于模型训练结果或模型精度报告。

## 当前项目转换记录

转换脚本为 `scripts/prepare_gc_kitchen.py`，输出位于被 Git 忽略的 `data/processed/gc_kitchen_stove_state_v2/`。目标类别依次为 `flame`、`flame-reflection`、`no-flame`。原始类别 1、2 合并为可见火焰类别，类别 0 和 3 分别保留。逐图映射清单为该目录中的 `preparation_manifest.json`，转换后的结构审计报告输出在 `outputs/gc_kitchen_stove_state_v2_audit.json`。

来源与许可记录见 `docs/dataset_manifest_gc_kitchen_v6.csv`。语义复核尚未完成，当前映射是明确的工程试验定义，仍需结合原图抽样人工确认。

映射属于本项目的训练定义，提交论文结论前仍要复核边界框语义。公开划分未重切，test 只能作探索性诊断，不能作独立场景性能证明。人员检测由另一个 COCO 模型负责，公开厨房数据不能训练人员在位能力。
