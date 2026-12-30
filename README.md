# 基于YOLO的灶台离人干烧预警系统的设计与实现

Windows 用户可从桌面或开始菜单打开“灶安 StoveGuard”。[安装、启动和语音设置](stove_guard/docs/desktop_app_plan.md) 说明了本机数据目录、桌面与网页共用服务的方式及离线打包步骤。火焰使用红框，人员使用绿框，锅具使用蓝框。视频导入、标定、回放与仿真统一从“视频分析”进入。

[监测与视频分析并行运行](stove_guard/docs/监测与视频分析并行运行.md) 说明了独立启停、预警优先级、断流恢复和专项验证结果。

此前更新见[蓝火复查与来源隔离](stove_guard/docs/蓝火复查与来源隔离.md)。实时摄像头与演示、视频分开统计。重复健康日志按状态归并。监测保留 V7，图片页可选 V11 实验权重。俯视锅底蓝火仍需独立验证。Python 219 项、Node 21 项通过。

此前实验见[新增数据与合成对照](stove_guard/docs/新增数据与合成对照.md)。候选误报增加，默认部署保持 V7。此前实验见[蓝火与暗光对照](stove_guard/docs/蓝火与暗光对照.md)。保留 V7，模型页可选暗光增强。179 项 Python 测试通过。

前一阶段见[项目本体五阶段验收](stove_guard/docs/项目本体五阶段验收.md)。本机优先使用火焰 V7 best 与锅具 V2。模型页可切换配置、查看实验及主机负载。离线视频支持区域绘制、暂停、变速和分段分析。178 项 Python 测试及 18 项前端测试通过。俯视蓝火仍漏检。仓库不含权重和原始数据。下文旧版本数字与限制为历史记录。


当前补充已接入离线中文喊话、当前事件 10/20/30 分钟提醒豁免与到期补报。本机 HTTP webhook 和 SMTP 收发已验证，真实外部推送与厨房误报率仍未验证。规则和边界见 `stove_guard/docs/离线语音与限时豁免.md`。

本项目通过本机摄像头或本地视频观察灶台区与作业区。持续检出灶火且作业区未检出人员时，系统按离人时长逐级预警。锅具检测提供辅助信息，系统不测量锅内液位或温度。论文工作稿及修订记录见[毕业论文工程](毕业论文工程/README.md)。

项目是毕业设计验证原型，不是燃气安全认证产品。视觉结果不能直接证明锅内已经干烧，系统也不控制燃气阀或灭火设备。真实精度、真实摄像头长时间稳定性尚未验证，论文与答辩不得使用未测得的数字。

## 当前状态

已加入 [监测开关与按需运行](stove_guard/docs/监测启停与按需运行.md)。`serve` 和 `demo` 默认待机，登录后在“监测开关”点击开始。停止监测会释放对应视频源，独立回放和按需图片检测仍可用。该阶段回归为 156 项通过，12 个页面 HTTP 200。需要进程启动后自动值守时可显式添加 `--autostart`。

2026-12-29 完成 [画面闪烁修复与三维灶台](stove_guard/docs/三维灶台与画面闪烁修复.md)。换帧取消透明度渐变，去除合成全画面亮度波动，接入原创 Blender 三维预渲染场景并明确脚本来源。八种素材随项目离线分发，运行时无需 Blender。最新完整回归为 153 项通过，11 个页面 HTTP 200，模型权重未改。

2026-12-29 完成 [实时检测改进与模型迭代方案](stove_guard/docs/实时检测改进与模型迭代方案.md)。默认隐藏固定标定线，当前帧目标框按类别和置信度显示，总览使用大画面与处置栏，支持单路放大。合成场景明确标记脚本与 SIM。蓝火漏检和锅具误检仍存在，未替换模型。最新完整测试为 149 项通过，11 个页面 HTTP 200，详见 [本轮验收记录](stove_guard/docs/evidence/live_monitor_acceptance.md)。

2026-12-29 新增 [三项优先任务验收记录](stove_guard/docs/三项优先任务验收记录.md)。本机已整理 16 张带来源和失败案例的答辩图片及离线结果页。旧火焰模型的蓝火漏检、数据相似性和来源标签问题已记录。候选完成 10 轮重训但留出蓝火仍漏检，因此未采用。人工选图配合的浏览器预览、结果展示、重复检测、损坏及超限反馈、重新选图和错误后恢复已验收通过，未声称自动选图或模型准确性通过。

- **答辩图片演示**。导航“图片检测”（`/images`）支持本机选图并调用实际模型，展示检测框、类别、置信度与各后端状态，无需厨房摄像头。图片默认不保存，也不触发离人计时和告警。详见 [图片检测与答辩演示](stove_guard/docs/图片检测与答辩演示.md)。

- **本地 Web 控制台已可用**：总览（实时画面 + 状态机 + 今日统计）、预警记录（筛选/分页/详情/截图/处置时间线/确认）、统计分析（日周月分桶、等级分布、确认率、按摄像头、通知失败、CSV 导出）、摄像头管理、阈值与通知设置、模型与数据状态、用户管理（admin/user）、账号、帮助。
- **判定链路已打通**：USB / 视频文件 / MJPEG / 合成演示四种源 → 画面健康（空帧、黑屏、冻结、过期、分辨率异常）→ 火焰与人体检测（含区域多边形）→ 双窗口投票去抖 → 五态机（`INIT` / `MONITORING` / `AWAY_TIMER` / `RISK_ALERT` / `FAULT`）→ 三级阈值 60/120/240 秒（可改）→ 事件、截图与通知。
- **通知**：页面弹卡 + 浏览器标题 + WebAudio + 本机蜂鸣已实现；webhook 与邮件通道代码已实现但**未做真实联调**。确认后静默覆盖全部等级，风险继续计时分级，静默到期恢复提醒。
- **数据与模型**：火焰三类准备集（`flame`、`flame-reflection`、`no-flame`）已审计，人员检测由独立 COCO 模型承担。Kitchen Safety v9 单类锅具模型已训练 30 轮并完成公开分组留出评估，现已接入独立实时检测后端。页面分别展示火焰、人体、锅具后端状态及锅具检测状态。公开数据表现不能代表家庭厨房泛化或干烧识别。
- **训练**：GPU 训练与 ONNX 导出链路已跑通。30 轮混合精度任务在第 2 轮发生 CUDA illegal instruction 后中止，随后关闭 AMP 的 10 轮基线完成。验证记录和权重哈希见 `stove_guard/docs/training_run_gc_kitchen_v6_baseline.md`。来源 train/valid 近似图像泄漏风险仍在，验证数字只作项目内初始基线，不能声称识别真实干烧或泛化到家用环境。
- **测试**。156 项 pytest 通过，需用项目内 `--basetemp` 避开本机 `%TEMP%` 权限问题。前端逻辑回归与 12 个页面 HTTP 检查通过。人工选图配合的浏览器上传功能已验收，真实灶台场景模型效果仍未验证。
- 历史兼容：早期 `outputs/events.csv` 事件日志与 `scripts/run_monitor.py` 窗口入口仍保留，但新功能以 SQLite + Web 为准。

## 目录

```text
stove_guard/
├── configs/       旧版项目配置（运行期设置以数据库为准）
├── docs/          交付清单、需求矩阵、架构图（含 PNG）、阶段报告、安装运行、演示脚本、论文对照
├── scripts/       环境/模型/数据检查、标定、训练、旧版监测入口、图渲染、答辩演示备份
├── src/stove_guard/
│   ├── web/       HTTP 服务器、路由、模板、静态资源
│   ├── service.py 取帧、检测、判定、事件、通知的主循环
│   ├── storage.py SQLite 全部读写（10 张表）
│   └── ...        state_machine / temporal / detector / sources / notifier 等
├── tests/         自动回归与前端逻辑检查
├── data/          本地数据目录，不提交原始数据
├── models/        本地权重目录，不提交模型文件
└── outputs/       本地运行输出（数据库、截图、日志），不提交生成物
```

## 快速开始

Windows x64，Python ≥ 3.10（当前 `.venv` 为 3.13.2，**不要重建**）。从 `stove_guard` 目录执行：

```powershell
cd stove_guard
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps --no-build-isolation

# 自检（应输出 SELFTEST PASS：8/8 项通过）
.\.venv\Scripts\python.exe -m stove_guard selftest

# 登记仿真源并打开浏览器，保留监测设置
.\.venv\Scripts\python.exe -m stove_guard demo --port 8080
```

`demo` 会在首次初始化时生成并打印管理员口令。登录后进入“视频分析”，选择仿真源并用 8 / 16 / 24 秒方案分析，即可查看三级预警和恢复。监测开关独立控制已启用的设备。

接入真实摄像头：

```powershell
.\.venv\Scripts\python.exe scripts\probe_camera.py          # 确认索引可读
.\.venv\Scripts\python.exe scripts\calibrate_zone.py        # 现场点选灶台/作业区
.\.venv\Scripts\python.exe -m stove_guard serve             # 打开 http://127.0.0.1:8080
```

也可用 `stove-guard.exe`（`pyproject.toml` 已注册 console script）。

## 数据准备与训练

原始数据审计、类别语义与切分风险见 `stove_guard/docs/dataset_audit_gc_kitchen_v6.md`。数据转换脚本会生成可复核映射和逐图 manifest，`flame-reflection` 与 `no-flame` 保持单独类别。运行实际训练前要再次审阅映射框，并为论文主结论准备按采集场次独立的数据。

```powershell
.\.venv\Scripts\python.exe scripts\audit_dataset.py --data data\processed\data.yaml
.\.venv\Scripts\python.exe scripts\train_model.py --data data\processed\gc_kitchen_stove_state_v2\data.yaml --base-model models\pretrained\yolo11n.pt --epochs 10 --imgsz 640 --batch 4 --device 0 --no-amp --name gc_kitchen_v6_baseline_10ep_noamp
```

训练默认在 `val` 上做训练过程验证并导出 ONNX，不会自动用来源 `test` 生成独立测试结论。只有加 `--evaluate-published-test` 才会运行来源 test，并在报告里明确标记为探索性诊断。论文主结果应来自独立场次测试集。

## 测试与验收

```powershell
New-Item -ItemType Directory -Force -Path .pytest-tmp\local-check\basetemp | Out-Null
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp .pytest-tmp\local-check\basetemp
.\.venv\Scripts\python.exe -m compileall -q src scripts tests
.\.venv\Scripts\python.exe -m stove_guard --help
git diff --check
```

若 pytest 报 `PermissionError`/`WinError 5`，是本机 `%TEMP%\pytest-of-shiboyu` 目录 ACL 问题，先把 `TEMP`/`TMP` 指到可写目录再跑。

## 能做什么、不能做什么

| 能做 | 不能做 |
| --- | --- |
| 判断作业区是否有可见火焰、区内是否有人 | 判断锅内液位、锅温或"已经干烧" |
| 按 60/120/240 秒三级提醒，页面+声音 | 代替人看火、自动关火、控制燃气阀 |
| 记录事件、截图、处置时间线与统计 | 提供经真实数据验证的准确率 |
| 本地多用户、多摄像头、权限分离 | 手机 App、云端同步、远程控制 |
| 断流/黑屏/冻结时明确报"监测不可用" | 在画面不可用时保证安全 |

## 文档索引

| 文档 | 用途 |
| --- | --- |
| [交付清单](stove_guard/docs/交付清单.md) | 交付物对照、十项需求状态、未交付与阻塞、验收命令 |
| [需求追踪矩阵](stove_guard/docs/需求追踪矩阵.md) | 每条需求 → 代码证据 → 测试 → 缺口 → 是否需导师确认 |
| [架构与图](stove_guard/docs/架构与图.md) | 架构图、五态图、10 表 ER 图、事件时序图（Mermaid + `docs/diagrams/*.png`） |
| [安装与运行](stove_guard/docs/安装与运行.md) | 环境、命令、页面操作、排错、重置 |
| [演示脚本](stove_guard/docs/演示脚本.md) | 3–5 分钟答辩流程、兜底方案（含 `demo_backup.py`）、答辩红线 |
| [测试报告](stove_guard/docs/测试报告.md) | 99 项测试清单与场景断言、原始输出 |
| [数据与模型](stove_guard/docs/数据与模型.md) | 数据现状、许可、manifest、训练与评测口径 |
| [阶段报告](stove_guard/docs/阶段报告.md) | A–F 六阶段目标、证据、阻塞分类 |
| [论文修订对照](stove_guard/docs/论文修订对照.md) | 论文 34 条问题的删除/改写/保留建议 |
| [数据集计划](stove_guard/docs/dataset_plan.md) | 采集、标注、划分与安全边界 |
| [v6 数据审计](stove_guard/docs/dataset_audit_gc_kitchen_v6.md) | 文件完整性、类别统计、近似图像跨划分风险和使用决定 |

## 数据与隐私

原始视频、图像、标注、训练权重和运行输出默认保留在本地并由 `.gitignore` 排除。提交前请检查 Git 暂存区，避免意外上传个人画面、数据集、凭据或大型二进制文件。若后续使用公开数据集，应在数据说明中记录来源、许可和处理方式。

## 开发原则

1. 将目标检测与持续时间判定分开实现和测试。
2. 把预警阈值放在设置/配置中，实验确定前不把它们描述为已验证的安全阈值。
3. 以可复现实验记录支持论文中的精度、延迟和误报等结论；没有记录就不写数字。
4. 对摄像头失效、模型未加载和检测不确定等情况提供明确状态提示，绝不把"看不见"当作"安全"。

## 许可与数据说明

当前仓库尚未声明开源许可证。仓库代码、模型权重、数据集及第三方材料的许可状态应分别确认后再公开使用。
