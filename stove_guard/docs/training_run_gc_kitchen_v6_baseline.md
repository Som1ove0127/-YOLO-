# 初始模型训练记录

## 运行边界

本记录对应 2026-12-28 的一次 10 轮初始基线训练。来源为 Roboflow `gc_kitchen_annotation` v6 的原始官方划分。模型从本地 COCO `yolo11n.pt` 初始化，目标类别为 `flame`、`flame-reflection`、`no-flame`。

该记录用于保留真实执行结果和定位工程阶段。它不是独立场景测试报告，也不能用于声称家用灶台准确率。原始审计发现 train 与 valid 之间存在大量近似图像，按 pHash 距离不大于 8 检出的 223 张验证图中有 209 张在 train 找到近邻。该风险可能使验证分数偏高。

## 训练配置

```text
Data: data/processed/gc_kitchen_stove_state_v2/data.yaml
Base model: models/pretrained/yolo11n.pt
Model: YOLO11n
Epochs: 10
Image size: 640
Batch: 4
Device: NVIDIA GeForce RTX 4060 Laptop GPU, CUDA:0
AMP: disabled
Seed: 42
Source test split: not run
```

训练产物和逐轮结果位于 Git 忽略的 `models/runs/gc_kitchen_v6_baseline_10ep_noamp/`。最佳权重为 `weights/best.pt`，导出模型为 `weights/best.onnx`。ONNX 在本机 ONNX Runtime CPU 后端上通过了单图推理检查。未把权重加入 Git，也未将其配置为正式运行模型。

## 验证集记录

训练完成后的验证输出包含 223 张图、845 个实例。下列值是该公开数据划分上的验证指标，保留到三位小数。

| 类别 | Precision | Recall | mAP50 | mAP50–95 | 实例数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| flame | 0.846 | 0.890 | 0.906 | 0.458 | 481 |
| flame-reflection | 0.725 | 0.863 | 0.851 | 0.396 | 175 |
| no-flame | 0.670 | 0.686 | 0.705 | 0.269 | 189 |
| overall | 0.747 | 0.813 | 0.821 | 0.375 | 845 |

这些指标只描述当前转换定义和原始来源验证划分，不代表独立测试效果。公开 test 指标未执行。由于近似图像跨集合风险，本项目不把本记录作为论文主结果。

## 文件校验

```text
best.pt SHA-256   991EBF23281A58060D6363AA85FBAEBB2E52DB5603E5E7E408A5B294503887DC
best.onnx SHA-256 44226E865C143DAE3018318376759A08E4383077617C74F9E62E59B7054B3F07
```

后续若人工修订类别边界、换数据、改训练参数或重新训练，必须新建记录并更新对应哈希，不覆盖本次结果。
