# 灶安 StoveGuard · 开发与运行

[返回项目首页](../README.md) · [安装与运行](docs/安装与运行.md) · [版本与发布](docs/版本与发布.md) · [测试报告](docs/测试报告.md) · [桌面端说明](docs/desktop_app_plan.md)

从仓库根目录进入 `stove_guard` 后执行以下命令。首次使用时按[首页的步骤](../README.md)创建虚拟环境并安装项目。只查看仿真和预警流程可直接使用首页的轻量安装方式。

管理员可在「系统管理 → 阈值与通知」创建本机恢复点，或从桌面端「运行状态」进入。数据库备份不包含媒体，迁移时请按[备份说明](docs/安装与运行.md#7-数据与输出位置)保存原文件。

## 真实图片、录像与摄像头

使用与机器匹配的 PyTorch 和 torchvision。下面给出基础安装命令。已有适配显卡的 PyTorch 环境时，跳过第一条安装命令。`requirements.lock.txt` 记录开发机的环境快照，其中含 CUDA 专用版本。

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch torchvision
& $python -m pip install -r requirements.txt
& $python -m pip install -e . --no-deps
& $python -m pip check
```

模型权重需另行取得或训练，路径相对本目录。以下为本机验收使用的配置。

| 用途 | 路径 | 说明 |
| --- | --- | --- |
| 四模型 E / 高性能单模型 | `models/runs/flame_focus_0101/recover/weights/best.pt` | 补标版 |
| 四模型 I | `models/runs/flame_medium_0101/medium/weights/best.pt` | 中型网络 |
| 四模型 P | `models/runs/flame_overlap_stage2/overlap/weights/best.pt` | 定位优化 |
| 四模型 M | `models/runs/flame_oriented_next/oriented/weights/best.pt` | 旋转增强 |
| 双模型 E | `models/runs/eipm_20270102_144908_144728/extension/to80/E/weights/best.pt` | 冻结版 |
| 双模型 M | `models/runs/eipm_20270102_144908_144728/M/weights/best.pt` | 冻结版 |
| 火焰 R18S | `models/runs/r18_flame_s_42/weights/best.pt` | YOLO11s，种子 42，默认置信度 0.45 |
| 火焰 R13 | `models/runs/r13v21_flame_balance/blend50.pt` | 暖色明火复查与旧版回退 |
| 锅具 R15 | `models/runs/r15_review_cookware/weights/best.pt` | 默认置信度 0.35 |
| 人体 | `models/pretrained/yolo11n.pt` | COCO 人体类别 |
| 蓝火辅助 V9 | `models/runs/flame_v9_composite/weights/best.pt` | 可选，用于已标定灶台的局部复查 |

[自动发现顺序](src/stove_guard/profiles.py)为四模型、双模型、R18S 配合 R13、R13、V7、早期基线。锅具依次尝试 R15、V2。自动发现只检查文件是否存在。启动后在 **系统管理 → 模型与数据** 查看实际加载状态。新建库默认使用 CPU，既有配置保留。使用 CUDA 时先验证推理环境，再将推理设备设为 `0`。

[火焰融合模型接入](docs/火焰融合模型接入.md)列出各组合固定阈值和单视频覆盖规则。切换全局方案前先停止监测和分析。四模型与双模型的 E、M 文件及评测集均不同。

```powershell
& $python -m stove_guard serve --open --port 8080
```

- 图片检测可单独运行。视频分析支持导入、区域标定、回放与事件查询。
- 实时监测默认待机。登记摄像头、核对区域与时长后，在“监测开关”启动。实时监测与视频回放[独立启停](docs/监测与视频分析并行运行.md)。
- Windows 桌面端另装 `requirements-ui.txt`，用 `& $python desktop\desktop.pyw` 启动。打包需要额外权重与 Windows 构建工具，见[客户端文档](docs/desktop_app_plan.md)。

## 代码导航

[架构图与配置生效规则](docs/架构与图.md)说明监测调度、检测接口、数据库分工，以及如何从 YAML 显式导入预警参数。日常运行直接在「阈值与通知」中调整，Web 和桌面端共用同一套逻辑，设置保存在各自工作目录的数据库中。

| 目录 | 内容 |
| --- | --- |
| [src/stove_guard](src/stove_guard/) | 视频采集、检测器、时序确认、状态机、事件、通知、鉴权与 SQLite 存储 |
| [src/stove_guard/web](src/stove_guard/web/) | 本机 HTTP 服务、页面渲染、表单及静态资源 |
| [desktop](desktop/) | PySide6 客户端、Windows 启动器与安装程序源码 |
| [examples](examples/) | 4 张可直接上传的样例、YOLO 标注与图片检测结果 |
| [scripts](scripts/) | 数据检查、训练、模型比较、回放验证、客户端构建 |
| [tests](tests/) | Python、JavaScript 与桌面端功能检查 |
| [docs](docs/) | 实现说明、历史实验和评测摘要，模型页面读取部分 [evidence](docs/evidence/) 文件 |

## 实验与复核

按先后顺序查阅[数据复核与微调](docs/第15批独立复核与微调.md)、[合成数据对照](docs/第16批蓝火合成对照实验.md)、[训练集与验证集](docs/第16批训练集与验证集复测.md)、[历史模型与视频回放](docs/第17批模型切换与视频验收.md)。各轮的训练数据和测试条件有差异，早期文档中的默认配置与测试数量仅对应当时版本。

[自动化测试](docs/测试报告.md)可在不下载训练集的情况下执行。重跑训练和真实视频验收需要匹配的数据、权重和本地素材。数据库、截图、日志、导入录像均留在本地工作目录。
