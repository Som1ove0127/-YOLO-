# 基于YOLO的灶台离人干烧预警系统的设计与实现

**灶安 StoveGuard** 是一套在本机运行的厨房监测系统，提供 Windows 桌面端和 Web 控制台。系统持续观察灶台区与作业区。灶火仍在、人员离开时，系统开始计时，分级提醒并保存事件，方便事后回查。

[快速安装](stove_guard/docs/安装与运行.md) · [核心源码](stove_guard/src/stove_guard/) · [桌面客户端](stove_guard/desktop/) · [模型与评测](stove_guard/docs/火焰融合模型接入.md) · [v0.3.1 发布与验收](stove_guard/docs/版本与发布.md) · [自动化测试](stove_guard/tests/)

## 图片检测效果

[![人员操作、双炉蓝火及锅底火焰的实际检测结果](stove_guard/examples/preview.jpg)](stove_guard/examples/README.md)

红框标识火焰，蓝框标识锅具，绿框标识人体。图中百分比为各框的置信度。以上是从训练集、验证集和开发留出集中挑选的成功案例，同阶段的评测见[历史回放记录](stove_guard/docs/第17批模型切换与视频验收.md)。

[查看 4 张原图、空灶台对照与来源](stove_guard/examples/README.md) · [YOLO 标注](stove_guard/examples/labels/) · [原始预测框与置信度](stove_guard/examples/predictions.json)

## 快速体验

在 Windows PowerShell 中打开仓库根目录。以下命令适用于首次下载源码、已安装 Python 3.13 的电脑。已有项目虚拟环境时跳过创建步骤。

```powershell
cd stove_guard
py -3.13 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install numpy opencv-python Pillow PyYAML
& $python -m pip install -e . --no-deps
& $python -m stove_guard selftest
& $python -m stove_guard demo --port 8080
```

1. 自检通过时显示 `SELFTEST PASS`。服务启动后自动打开本机网页，首次建库的管理员账号和随机口令显示在终端。
2. 登录后在 **监控总览** 点击 **开始监测**，启动所有已启用设备。内置仿真按离人后的 8、16、24 秒逐级预警。只想运行一轮仿真时，进入 **视频分析 → 启动场景仿真**，无需摄像头、显卡或模型文件。
3. 在 **预警记录** 中查看仿真来源的事件和处置时间线。用 `Ctrl+C` 关闭服务。

仿真画面和检测框由脚本生成，用于检查预警流程。实际图片、录像和摄像头检测需要另行准备 [推理依赖与模型权重](stove_guard/README.md)。仓库仅附 4 张样例及标注，完整数据集、模型权重、个人录像、数据库和安装包均保留在本地。

## 系统功能

| 功能 | 实现方式 |
| --- | --- |
| 图片检测 | 上传本机图片，显示火焰、人体和锅具的检测框及置信度。单张图片不触发离人计时。 |
| 视频分析与实时监测 | 支持本地视频、摄像头和多路监测，可标定灶台区和作业区，提示离线、黑屏和画面冻结。 |
| 离人预警 | 根据区域内的灶火和人员状态连续计时。正式默认阈值为 60、120、240 秒，同一次离人持续更新一条事件。 |
| 通知与处置 | 页面提醒、本机语音、确认静默、限时豁免，按阶段回看截图和处置时间线。 |
| 数据与维护 | 按本地小时统计事件，管理员可导出运行诊断、备份和恢复本机数据库。 |
| 三维仿真 | 可旋转和缩放灶台、切换视角，观察脚本驱动的离人预警。仿真与模型检测分别标记。 |
| 桌面客户端 | 托盘值守、监测开关、模型加载状态、运行负载、页面中断恢复、断线重试和退出确认。 |
| 管理与统计 | 管理员与普通用户分权，支持设备管理、条件检索、日周月统计和 CSV 导出。 |

## 实现与验证

- [检测器](stove_guard/src/stove_guard/detector.py) 负责目标识别与区域判断。[时序处理](stove_guard/src/stove_guard/temporal.py) 抑制短时波动，[状态机](stove_guard/src/stove_guard/state_machine.py) 负责离人计时和分级预警。
- 火焰自动发现优先使用 E + I + P + M，缺文件时尝试 E + M，再尝试历史单模型方案。锅具优先 R15，人体采用 COCO YOLO11n。管理员可以在「系统管理 → 模型与数据」选择高精度、均衡或高性能，视频和设备可单独配置。详见[模型与阈值](stove_guard/docs/火焰融合模型接入.md)。
- 实际监测与视频分析在预警触发、升级时记录判定依据。事件详情可回看轻提示、警示、紧急和确认解除时实际保存的画面，并展示最新分级依据和结束原因。仿真不产生模型置信度。
- [安装与运行](stove_guard/docs/安装与运行.md) 介绍源码启动、监测配置与排错。[桌面端说明](stove_guard/docs/desktop_app_plan.md) 介绍客户端运行与打包。[测试报告](stove_guard/docs/测试报告.md) 区分源码副本与本机完整环境的验证范围。

**适用范围**　系统提示持续离人用火风险。锅具识别仅作辅助，摄像头无法直接测量锅内液位或温度。蓝火、遮挡和跨厨房场景仍有漏检、误检风险。系统不控制燃气阀，使用时仍需人员看护。
