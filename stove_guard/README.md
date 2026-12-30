# stove_guard 子项目

Windows 用户可从桌面或开始菜单打开“灶安 StoveGuard”。[安装、启动和语音设置](docs/desktop_app_plan.md) 说明了本机数据目录、桌面与网页共用服务的方式及离线打包步骤。火焰使用红框，人员使用绿框，锅具使用蓝框。视频导入、标定、回放与仿真统一从“视频分析”进入。

[监测与视频分析并行运行](docs/监测与视频分析并行运行.md) 说明了独立启停、预警优先级、断流恢复和专项验证结果。

此前更新见[蓝火复查与来源隔离](docs/蓝火复查与来源隔离.md)。实时摄像头与演示、视频分开统计。重复健康日志按状态归并。监测保留 V7，图片页可选 V11 实验权重。俯视锅底蓝火仍需独立验证。Python 219 项、Node 21 项通过。

此前实验见[新增数据与合成对照](docs/新增数据与合成对照.md)。候选误报增加，默认部署保持 V7。此前实验见[蓝火与暗光对照](docs/蓝火与暗光对照.md)。保留 V7，模型页可选暗光增强。179 项 Python 测试通过。

前一阶段见[项目本体五阶段验收](docs/项目本体五阶段验收.md)。本机优先使用火焰 V7 best 与锅具 V2。模型页可切换配置、查看实验及主机负载。离线视频支持区域绘制、暂停、变速和分段分析。178 项 Python 测试及 18 项前端测试通过。俯视蓝火仍漏检。仓库不含权重和原始数据。下文旧版本数字与限制为历史记录。


当前补充已接入离线中文喊话、当前事件 10/20/30 分钟提醒豁免与到期补报。本机 HTTP webhook 和 SMTP 收发已验证，真实外部推送与厨房误报率仍未验证。规则和边界见 `docs/离线语音与限时豁免.md`。

毕业设计主体代码：本地运行的灶台离人预警原型（多用户 Web 控制台 + SQLite + 五态判定）。仓库总览、能力边界与文档索引见上级目录的 `README.md`。

## 先跑起来

已加入 [监测开关与按需运行](docs/监测启停与按需运行.md)。`serve` 和 `demo` 默认待机，登录后进入“监测开关”点击开始，使用结束点击停止。停止监测会释放对应设备和推理任务，视频分析、历史查询与按需图片检测仍可用。该阶段回归为 156 项通过，12 个页面 HTTP 200。关闭网页不会停止已经开启的监测。

已接入 [三维灶台与画面闪烁修复](docs/三维灶台与画面闪烁修复.md)。默认演示使用随包分发的原创三维预渲染状态，运行时无需 Blender。取消视频透明度渐变，移除合成亮度波动。该阶段完整测试为 153 项通过，11 个页面 HTTP 200，模型权重未变。

实时监控本轮改进见 [实时检测改进与模型迭代方案](docs/实时检测改进与模型迭代方案.md)。固定标定区域默认关闭，目标框随当前处理帧更新并带类别及置信度，支持单路放大。脚本演示有明确 SIM 标记。完整回归为 149 项通过，11 个页面 HTTP 200，详见 [验收记录](docs/evidence/live_monitor_acceptance.md)。蓝火漏检和锅具误检仍需数据复核与重训，本轮没有替换权重。

本轮结果见 `docs/三项优先任务验收记录.md`。答辩样例位于本机 `outputs/defense_demo_pack/`，双击 `index.html` 可离线查看原图和实际输出。共 16 张图，保留蓝火漏检和锅具误检。样例包采用旧默认模型，候选重训不会自动替换默认配置。人工选图配合的浏览器预览、结果展示、重复检测、损坏及超限反馈、重新选图和错误后恢复已通过功能验收，不能据此声称模型准确性通过。

打开“视频分析”（`/defense`），管理员点击默认视频的“开始分析”按钮即可进行单源回放。系统按视频时间计时，页面显示各级首次触发位置，结束后可查本段事件、查看截图或重新播放。快捷按钮仅对本次使用 2 / 5 / 8 秒阈值，不修改常规设置。启动、跳转或停止回放都不会停止实时摄像头。

主视频保存在本机运行目录，仓库不分发视频、标定数据库或权重。换机后需部署模型并在“切换素材、调整阈值与导入视频”中导入有权使用的文件。展开视频库的“标定区域与修改名称”，按机位画好灶台区和作业区，勾选“设为默认分析视频”并保存。人体位置取检测框底边中点。宽度至少 960 像素的本地回放将锅具推理尺寸提高到至少 960，并用 IoU 0.35 抑制重复框。锅具仅作辅助提示。演示结果只说明该次回放的检测和预警过程，无法证明锅内干烧，也不能作为独立精度评估。

答辩以本地图片展示模型效果时，登录后进入“图片检测”（`/images`），选择 JPG、PNG 或 WebP 并点击“开始检测”。无需连接摄像头，可查看检测框、置信度与火焰/人体/锅具各后端状态。输入限制、模型加载规则和演示边界见 `docs/图片检测与答辩演示.md`。

```powershell
.\.venv\Scripts\python.exe -m stove_guard selftest          # 应输出 SELFTEST PASS：8/8
.\.venv\Scripts\python.exe -m stove_guard demo --port 8080  # 合成演示，自动开浏览器
```

`demo` 会打印随机初始管理员口令。真实摄像头：`scripts\probe_camera.py` → `scripts\calibrate_zone.py` → `python -m stove_guard serve`。

## 子命令

| 命令 | 作用 |
| --- | --- |
| `serve` | 启动 Web 服务，默认待机，在监测开关页面开始或停止，支持显式 `--autostart` |
| `demo` | 登记仿真源并打开网页，保留正式阈值。在视频分析中可选压缩计时 |
| `simulate` | 终端跑合成序列并断言"离人报警→升级→恢复"，打印事件与投递统计 |
| `selftest` | 8 项自检：建库、账号、密码拒绝、事件生命周期、状态机升级/恢复、模拟源出帧、事件策略构造 |
| `init` | 只初始化数据库与管理员 |
| `create-user` | 新建账号（`--role admin|user`） |

## 常用检查

```powershell
.\.venv\Scripts\python.exe scripts\check_environment.py
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp outputs\pytest-runs\local-check
.\.venv\Scripts\python.exe -m compileall -q src scripts tests
```

pytest 若报 `WinError 5`，先把 `TEMP`/`TMP` 指到可写目录（本机 `%TEMP%\pytest-of-shiboyu` ACL 有问题）。

## 数据与模型现状

- `data/raw/gc_kitchen_annotation_v6_yolov8/` 是原始 v6 数据。项目映射副本由 `scripts\prepare_gc_kitchen.py` 生成到 `data/processed/gc_kitchen_stove_state_v2/`，类别为 `flame`、`flame-reflection`、`no-flame`，映射记录在本地 `preparation_manifest.json`。
- 转换后数据完整性审计已通过，按原来源划分有 5,010 张训练图、223 张验证图、113 张测试图。来源测试集存在近似图像跨划分风险，因此仅供探索性诊断，不能作为独立场景泛化结果。
- 已完成关闭 AMP 的 10 轮火焰初始基线。Kitchen Safety v9 单类锅具模型已完成 30 轮训练和公开分组留出集评估，详见 `docs/training_run_kitchen_safety_pot_v2.md`，并已接入独立实时检测后端。总览展示锅具检测状态，模型与数据页分别列出火焰、人体、锅具后端状态，设置页可调整锅具置信度和权重路径。公开数据指标不代表真实厨房效果，现场验证仍未完成。
- 数据集审计：`scripts\audit_dataset.py --data data\processed\gc_kitchen_stove_state_v2\data.yaml`。
- 当前火焰基线命令：`python scripts\train_model.py --data data\processed\gc_kitchen_stove_state_v2\data.yaml --base-model models\pretrained\yolo11n.pt --epochs 10 --imgsz 640 --batch 4 --device 0 --no-amp --name gc_kitchen_v6_baseline_10ep_noamp`。正式论文结论前仍需复核标注语义并准备按场次独立采集的测试集。
- 数据许可、manifest、训练与评测口径见 `docs/数据与模型.md`。

Web 控制台“模型与数据”页展示本地数据集类别与实际划分图像数、训练准备集，以及各摄像头火焰、人体、锅具后端状态与权重路径。总览逐摄像头展示火焰、人体、锅具当前检测信息。锅具只表示可见锅具，不推断锅内液位或真实干烧。页面刻意不把公开数据或冒烟结果写成现场性能指标。

Windows 桌面端已接入，安装与打包见 [桌面客户端说明](docs/desktop_app_plan.md)。

## 输出与隐私

运行输出（`outputs/stove_guard.db`、`outputs/snapshots/`、日志）默认被 `.gitignore` 排除，只留本机。事件截图路径相对 `outputs/` 存储，`/api/snapshot/{id}` 会做防穿越校验。早期的 `outputs/events.csv` 日志入口仍保留，但新用法以数据库与 Web 为准。

## 文档

`docs/` 下按用途分：交付清单（先看这个）、需求追踪矩阵、架构与图（含 `docs/diagrams/` PNG）、安装与运行、演示脚本、测试报告、数据与模型、阶段报告、论文修订对照、数据集计划。

现场演示兜底：`scripts\demo_backup.py --serve` 用预置的 14 条演示种子历史数据打开控制台（种子明确标注“不是实验数据”），命令见 `docs/演示脚本.md` 第 11 节。
