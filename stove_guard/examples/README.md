# 灶台图片检测样例

选择下表中的原图，在已配置权重的灶安客户端中打开 **图片检测**，选择“当前配置”并开始检测。可对照下图查看预测位置。单张图片只展示目标识别，离人计时和分级预警需要连续画面。

![三种灶台场景的模型预测](preview.jpg)

| 原图 | 项目分区 | 本次检测结果 |
| --- | --- | --- |
| [人员操作 N036926](images/train/N036926.jpg) | 训练集 | 人体 84.8%，锅具 70.1%，火焰 45.8%。画面中仅有局部手臂，不能据此判断人员是否在作业区。 |
| [双炉蓝火 N037129](images/val/N037129.jpg) | 验证集 | 后方火焰 74.3%，前方火焰 45.4%。前方得分接近阈值。 |
| [锅底火焰 N036594](images/test/N036594.jpg) | 开发留出集 | 锅具 79.0%，火焰 51.5%。 |
| [空灶台 N035916](images/test/N035916.jpg) | 开发留出集 | 未输出检测框。仅说明这一帧的结果。 |

![空灶台对照原图](images/test/N035916.jpg)

## 如何读这些结果

- 这四张是按识别效果挑选的样例。百分比表示单个预测框的置信度。全量开发留出集的精确率、召回率和误框数见[模型评测](../docs/第17批模型切换与视频验收.md)。
- 通过本项目 `/api/detect-image` 逐图推理，使用 CPU、640 像素输入、火焰 R13（0.45）、锅具 R15（0.35）和人体 YOLO11n（0.40）。预览图按接口返回的所有框等比例绘制，类别文字改为中文，置信度保留一位小数。没有用标注框代替预测框。
- [预测记录](predictions.json) 保存权重与原图的 SHA-256、源文件名、类别、置信度和像素坐标 `[左, 上, 右, 下]`。不同推理环境的分数可能略有变化。
- [火焰标注](labels/flame/) 与 [锅具标注](labels/cookware/) 按任务分别保存。每个任务均为单类 YOLO 格式，每行依次为 `0 中心横坐标 中心纵坐标 宽 高`，坐标归一化到 0–1。空文件表示该任务无标注目标。本项目没有为这四张图单独标注人体真值。
- 火焰分区来自 `round13_v2_1/flame`，锅具训练样例来自 `round15_reviewed/cookware`，锅具验证和留出图来自 `round13_v2_1/cookware`。分区名按本项目记录，开发留出图曾用于模型比较。

## 来源和使用说明

许可依据各数据包随附的 `README.dataset.txt`。四张输入图均为项目数据中的 640 × 640 JPEG，按项目编号重新命名，文件内容未改动。标注采用项目复核版。

- N036926、N037129、N036594 来自 Roboflow Universe 的 [HKUST · FYP human_hand_fire_pot online_1 v2](https://universe.roboflow.com/hkust-ya8dx/fyp-human_hand_fire_pot-online_1/dataset/2)，导出包标注为 Public Domain。上方预览由这三张图片缩放、拼接并叠加本项目检测结果生成。
- N035916 来自 Roboflow Universe 的 [gas-stove-detetction · gas stove safety v1](https://universe.roboflow.com/gas-stove-detetction/gas-stove-safety/dataset/1)，由 Roboflow 用户提供，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。该图仅作空灶台对照。
