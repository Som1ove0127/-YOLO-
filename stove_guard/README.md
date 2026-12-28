# stove_guard 子项目

本目录包含毕业设计的 Python 项目骨架。仓库总览、安装步骤、运行检查方式和当前实现边界见上级目录的 `README.md`。

从本目录运行基础检查：

```powershell
.\.venv\Scripts\python.exe scripts\check_environment.py
.\.venv\Scripts\python.exe -m pytest -q
```

Once a local dataset has been prepared, validate it with `scripts\audit_dataset.py --data data\processed\data.yaml`.

默认 YOLO 权重路径在 `configs/project.yaml` 中。权重文件不随 Git 提交，首次运行模型检查前需自行准备获准使用的权重，并确认其类别定义与当前任务相符。

实时监测触发预警时会发出一次本机提示音，并把预警触发、解除和摄像头可用性变化写入 `outputs/events.csv`。日志只记录状态与 UTC 时间，不保存视频帧或截图。该提示仅为软件原型提示，不是燃气灶安全联锁。
