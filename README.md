# 面向燃气灶干烧风险的视觉监测与离人预警系统设计与实现

本仓库用于毕业设计项目的代码、配置、测试和技术文档管理。项目目标是构建一个在本地运行的视觉监测与风险提示原型，通过摄像头画面识别火焰和人员状态，并对持续离人且存在用火迹象的场景发出提示。

项目属于毕业设计验证原型，不是燃气安全认证产品。视觉结果不能直接证明锅内已经干烧，系统也不控制燃气阀或灭火设备。实际数据、评测结果和功能状态以仓库后续提交及实验记录为准。

## 当前状态

- 已建立 Python 项目骨架、基础配置和环境检查脚本。
- 已实现检测框到灶台区域的场景判定，以及“持续见火且区域内无人”的独立时序预警逻辑。
- 已加入灶台区域标定工具和本地实时监测原型入口。实时监测需要标定区域，并要求权重包含 `flame`、`person` 两类。
- 已加入 YOLO 数据集结构/标注审计和训练、留出测试、ONNX 导出的脚本。训练入口还没有在真实数据上运行，因为项目数据集尚未准备。
- 当前配置目标类别为 `flame` 和 `person`。现有 COCO 预训练权重不含 `flame`，项目专用数据与微调仍待完成。
- 摄像头实时管线、预警界面、事件存储和系统级评测仍在开发中。
- 数据集候选来源、标注边界和安全采集原则见 `stove_guard/docs/dataset_plan.md`。

## 目录

```text
stove_guard/
├── configs/       项目配置
├── scripts/       环境与模型检查脚本
├── src/           项目源码
├── tests/         自动化测试
├── data/          本地数据目录，不提交原始数据
├── models/        本地权重目录，不提交模型文件
└── outputs/       本地运行输出，不提交生成物
```

## 环境与运行

建议使用 Windows x64 和 Python 3.13。以下命令在 PowerShell 中从 `stove_guard` 目录执行。若已有 `.venv`，请继续使用现有环境，不必重建。

```powershell
cd stove_guard
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

先按 PyTorch 官方安装说明，为本机选择匹配的 PyTorch 和 CUDA wheel，然后安装其余依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

基础检查和测试：

```powershell
.\.venv\Scripts\python.exe scripts\check_environment.py
.\.venv\Scripts\python.exe -m pytest -q
```

After preparing `data\processed\data.yaml` and its image/label folders, run the dataset audit. It exits with an error until that local dataset exists.

```powershell
.\.venv\Scripts\python.exe scripts\audit_dataset.py --data data\processed\data.yaml
```

审计通过且包含独立 `test` 划分后，再运行训练流程。模型结果会写入本地忽略目录，不会自动加入 Git。

```powershell
.\.venv\Scripts\python.exe scripts\train_model.py --data data\processed\data.yaml --base-model models\pretrained\yolo11n.pt --epochs 100 --imgsz 640 --batch 8 --device 0
```

模型检查需要本地存在配置所指向的权重文件。可通过 `--image` 检查静态图片，或通过 `--camera` 检查摄像头：

```powershell
.\.venv\Scripts\python.exe scripts\check_model.py --image path\to\image.jpg
.\.venv\Scripts\python.exe scripts\check_model.py --camera 0
```

固定好摄像头后，可先标定灶台和附近操作区域。完成自建模型训练后，再启动本地监测窗口。当前 COCO 权重不含 `flame`，监测入口会拒绝使用它作为最终模型。

```powershell
.\.venv\Scripts\python.exe scripts\calibrate_zone.py
.\.venv\Scripts\python.exe scripts\run_monitor.py
```

桌面 Qt 界面依赖为可选项，当前项目尚未实现完整界面：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt
```

## 数据与隐私

原始视频、图像、标注、训练权重和运行输出默认保留在本地并由 `.gitignore` 排除。提交前请检查 Git 暂存区，避免意外上传个人画面、数据集、凭据或大型二进制文件。若后续使用公开数据集，应在数据说明中记录来源、许可和处理方式。

## 开发原则

1. 将目标检测与持续时间判定分开实现和测试。
2. 把预警阈值放在配置中，实验确定前不把它们描述为已验证的安全阈值。
3. 以可复现实验记录支持论文中的精度、延迟和误报等结论。
4. 对摄像头失效、模型未加载和检测不确定等情况提供明确状态提示。

## 许可与数据说明

当前仓库尚未声明开源许可证。仓库代码、模型权重、数据集及第三方材料的许可状态应分别确认后再公开使用。
