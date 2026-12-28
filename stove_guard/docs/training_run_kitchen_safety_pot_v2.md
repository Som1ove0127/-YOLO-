# 锅具检测训练记录

## 训练目标

使用 Kitchen Safety System v9 训练单类 `cookware` 检测器。`closed_pan`、`closed_pot`、`closed_pot_boiling`、`open_pot`、`open_pot_boiling` 和 `pan` 映射为同一类。沸腾类只贡献锅具框，不作为液位或干烧状态真值。

火焰检测继续由 `gc_kitchen_annotation` v6 的独立基线负责。两份来源类别覆盖范围不同，当前不合并为一个训练头。新锅具权重尚未接入实时监控链路。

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

训练状态：进行中。该节将在训练结束后填写实际结束轮次、val 指标、独立分组 test 指标、ONNX CPU 检查结果和权重 SHA-256。未完成前不报告精度数字。

本次 `test` 是按公开数据源组重建的留出集合。它不是家庭厨房现场测试，也不能证明干烧识别能力。
