# Kitchen Safety System v9 锅具数据审计

2026-12-29 补充发现，源 `fire` 标签中存在蓝白瓷盘等语义问题，`human` 包含仅手臂局部画面，valid/test 也含拼接图且缺少组件血缘。现有录制日期、文件名家族和字节哈希分组不能排除拼接组件泄漏。历史锅具测试分数仅描述对来源标签的拟合，不代表人工清洗后的独立泛化性能。详见 `火焰数据复核与跨来源评估.md`，问题样例与预测保留于答辩样例包。

## 来源与用途

- 数据集：Roboflow Universe `Kitchen Safety System` v9
- 来源页面：<https://universe.roboflow.com/diploma-2023/kitchen-safety-system/dataset/9>
- 导出格式：YOLOv8，来源导出 README 标注 CC BY 4.0
- 本地原始目录：`data/raw/kitchen_safety_system_v9_yolov8/`
- 本地处理副本：`data/processed/kitchen_safety_pot_v2_grouped/`，该目录由 `.gitignore` 排除
- 用途：训练单类可见锅具/平底锅检测器，不训练干烧分类器

## 清点结果

本地三个 split 目录实际含 7,897 张图像，train 6,966、valid 508、test 423。来源 `README.dataset.txt` 写为 7,732 张，与目录统计不一致，论文应采用本地清点值并记录该差异。

来源标注包含 12 类。完整标签行共 30,738 条，其中标准框 29,596 条、多边形分割标注 1,142 条。扩展 Windows 路径读取后，7,897 张图像均可配对并读取标签。另发现 1 份逐字节重复图像。

公开 split 中存在同源图像跨集合。按日期录制、已知视频系列、Roboflow 同源文件名和 SHA-256 重复关系分组后，原始划分有 82 个分组跨越多个 split，涉及 2,306 张图像。因此不沿用原始 train/valid/test 成员关系。

## 类别处理

只保留锅具存在检测，以下来源类统一映射为 `cookware`。

| 来源类别 | 目标类别 | 说明 |
| --- | --- | --- |
| `closed_pan` | `cookware` | 带盖平底锅 |
| `closed_pot` | `cookware` | 带盖锅具 |
| `closed_pot_boiling` | `cookware` | 来源标注为沸腾的带盖锅具 |
| `open_pot` | `cookware` | 开口锅具 |
| `open_pot_boiling` | `cookware` | 来源标注为沸腾的开口锅具 |
| `pan` | `cookware` | 平底锅 |

多边形标注以最小外接矩形转换为 YOLO 检测框。来源的 `fire`、`human`、`smoke` 等类别不进入该专用模型的目标类别。沸腾类别也只映射为锅具，不表示模型可判断液位或干烧。

## 新划分与审计

转换脚本为 `scripts/prepare_kitchen_safety_pot.py`。划分随机种子为 42，按录制日期/系列、同源增强文件及完全重复图像分组，约按 70/15/15 分配。生成数据的完整标签审计通过。

| 划分 | 图像 | 有锅具标注 | 无锅具标注 | 锅具框 |
| --- | ---: | ---: | ---: | ---: |
| train | 5,503 | 2,508 | 2,995 | 5,831 |
| val | 1,162 | 596 | 566 | 1,312 |
| test | 1,232 | 559 | 673 | 1,245 |

复现命令如下。

```powershell
.\.venv\Scripts\python.exe scripts\prepare_kitchen_safety_pot.py
.\.venv\Scripts\python.exe scripts\audit_dataset.py --data data\processed\kitchen_safety_pot_v2_grouped\data.yaml --report outputs\kitchen_safety_pot_v2_grouped_audit.json
```

## 结论边界

该划分能降低已识别的同源组跨集合泄漏，仍属于公开图片数据评测，不是家庭厨房现场测试。数据没有可靠的锅内液位、温度、无水状态或持续无人标签。它支持锅具检测实验，不能单独支持“识别真实干烧”的结论。

转换副本、训练权重和评测输出保留在本机。GitHub 只提交转换逻辑、审计说明和可复现命令，不提交数据、权重或本地逐图 manifest。
