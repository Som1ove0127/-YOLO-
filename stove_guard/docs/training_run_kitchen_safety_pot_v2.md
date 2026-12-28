# 锅具检测训练记录

## 训练目标

使用 Kitchen Safety System v9 训练单类 `cookware` 检测器。`closed_pan`、`closed_pot`、`closed_pot_boiling`、`open_pot`、`open_pot_boiling` 和 `pan` 映射为同一类。沸腾类只贡献锅具框，不作为液位或干烧状态真值。

火焰检测继续由 `gc_kitchen_annotation` v6 的独立基线负责。两份来源类别覆盖范围不同，当前不合并为一个训练头。训练记录生成时锅具权重尚未接入实时监控链路。2026-12-28 已完成独立后端接入，集成现状见 `docs/数据与模型.md` 和 `docs/测试报告.md`。

## 数据

分组转换规则和来源限制见 `docs/dataset_audit_kitchen_safety_v9.md`。训练副本在本机 `data/processed/kitchen_safety_pot_v2_grouped/`，该目录由 Git 忽略。数据完整性审计通过。

| 划分 | 图像 | 锅具正样本图 | 无锅具标注图 | 框数 |
| --- | ---: | ---: | ---: | ---: |
| train | 5,503 | 2,508 | 2,995 | 5,831 |
| val | 1,162 | 596 | 566 | 1,312 |
| test | 1,232 | 559 | 673 | 1,245 |

同一录制日期或来源系列、Roboflow 变体和 SHA-256 完全相同的图像不会跨划分。val 用于训练期间模型选择，test 保留到训练完成后单独评估。

## 训练配置

```text
Model: YOLO11n initialized from local COCO yolo11n.pt
Task: single-class object detection, cookware
Epochs requested: 30
Image size: 640
Batch size: 4
Device: NVIDIA GeForce RTX 4060 Laptop GPU, CUDA:0
AMP: disabled
Seed: 42
```

复现命令如下。

```powershell
.\.venv\Scripts\python.exe scripts\prepare_kitchen_safety_pot.py
.\.venv\Scripts\python.exe scripts\audit_dataset.py --data data\processed\kitchen_safety_pot_v2_grouped\data.yaml --report outputs\kitchen_safety_pot_v2_grouped_audit.json
.\.venv\Scripts\python.exe scripts\train_model.py --data data\processed\kitchen_safety_pot_v2_grouped\data.yaml --base-model models\pretrained\yolo11n.pt --epochs 30 --imgsz 640 --batch 4 --device 0 --no-amp --name kitchen_safety_pot_v2_grouped_30ep_noamp
```

## 训练和评估结果

训练于 2026-12-28 完成 30/30 轮。训练输出目录为 `models/runs/kitchen_safety_pot_v2_grouped_30ep_noamp/`，该目录由 Git 忽略。训练期间每轮都通过 val 选择权重，未启用 AMP。

### 分组留出集结果

使用 `scripts/evaluate_holdout.py` 在冻结的 `test` 划分运行一次 CUDA 评估，实际结果如下。

| 指标 | 结果 |
| --- | ---: |
| 图像数 | 1,232 |
| 锅具实例数 | 1,245 |
| Precision | 0.8387 |
| Recall | 0.7433 |
| mAP50 | 0.8286 |
| mAP50–95 | 0.6850 |

记录文件为本机 `outputs/kitchen_safety_pot_v2_grouped_holdout.json`。评估命令如下。

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_holdout.py --data data\processed\kitchen_safety_pot_v2_grouped\data.yaml --weights models\runs\kitchen_safety_pot_v2_grouped_30ep_noamp\weights\best.pt --imgsz 640 --device 0 --report outputs\kitchen_safety_pot_v2_grouped_holdout.json
```

同一权重导出的 ONNX 文件已用 ONNX Runtime 1.32.0 CPU provider 对一张 640×360 留出图完成单次功能检查，检查器报告约 24.6 ms/帧，输出 0 个框，命令退出成功。该测试图在 prepared test 中没有对应标签文件，属于无锅具标注的背景样本，因此 0 个框与该样本标签一致。它只是单张功能冒烟，不是速度基准，也不能单独证明检测质量。权重后来已接入独立 Web 实时检测后端，集成状态与现场验证边界见当前测试报告。

本次 `test` 是按公开数据源组重建的留出集合。它不是家庭厨房现场测试，也不能证明干烧识别能力。


## 文件校验

```text
best.pt SHA-256   FA2EF6C5448608B3BE9C055EC2CCEA22D174E5E2DF33DC2FD12F036616BA727E
best.onnx SHA-256 EAA834AD0E5F38BECEA4463468EC890432D9BC04F375429A5426930309526879
```

权重和运行输出保留在本机，受 `.gitignore` 排除，不随 Git 提交。
