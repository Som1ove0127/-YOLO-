# ODPlatform 讲义评审与灶台毕设技术选型说明

> 性质：评审结论整理，供论文“相关工作/实现说明”与答辩备查。依据：`ODPlatform两份讲义评审与灶台毕设建议.md`、任务书阶段 A、两份 HTML 讲义（去标签抽取核实）、本仓库代码（行号以 2026-12-28 15:20 版本为准，代码演进后按符号名检索）。
> 边界：本项目未获取、未部署 ODPlatform 源码，未执行其 `odp` 命令；讲义只作工程参考。本文只把仓库中已核实的文件与行为当作证据。

## 1. 结论

- 讲义提供的是一套“平台 + CLI + 桌面/Web 两端 + SQLite”的工程参考：Python 3.12 + uv 工作区、Ultralytics YOLO、FastAPI、Vue 3、PySide6、ONNX/TensorRT 导出与本地部署，并有 27 个题目方向、66 个扩展点、12 份样例代码。
- 本项目采用 Python 3.13 + Ultralytics YOLO11n + OpenCV + 区域几何判定 + 多帧去抖 + 帧健康检查 + 五态风险状态机 + 本地 SQLite + 本机网页（标准库 WSGI、服务端渲染，无 FastAPI/Vue/Node），声音与外发通知为可选。
- 本项目不是 ODPlatform：没有其源码，未部署运行，不依赖其服务、数据库或前端工程。

## 2. 讲义技术栈核实表

| 条目 | 讲义原文/证据 | 本项目实际 | 是否采用 |
| --- | --- | --- | --- |
| Python 版本 | D0 真机输出“Python 3.12.3，Linux-6.18.44”；依赖用 `uv sync --all-packages` 同步 | 3.13.2（`.venv/pyvenv.cfg`），`pyproject.toml:9` 要求 ≥3.10，用 pip + `requirements.lock.txt` | 否（版本与包管理均不同） |
| YOLO/Ultralytics | D7 示例基于 ultralytics，输出“ultralytics 8.4.237，onnx 1.23.2”，YOLO11n、320 输入 | `requirements.lock.txt` 锁定 ultralytics 8.4.262，YOLO11n（`models/pretrained/yolo11n.pt`），640 输入，flame/person 两类 | 部分（同用 Ultralytics + YOLO11n，版本与输入尺寸不同） |
| Web 后端 | D9 Web 端原文“apps/api（FastAPI，指令 odp-api）”，接口 `/api/v1/*`，告警截图落盘 | 自写 WSGI（`wsgiref.simple_server`，`web/http.py:1-4` 明确不用第三方框架），路由与 cookie 会话自行实现（`:135-186,312-327`） | 否（同为 HTTP 服务，框架与 API 风格不同） |
| 数据库 | D9 原文“var/api/app.db SQLite 数据库：历史记录、批量任务、当前模型、告警类别” | `storage.py:23-132` 自写 SQLite schema：users/sessions/cameras/events/event_actions/notification_targets/notification_deliveries/camera_health/system_logs/settings | 是（同为 SQLite，schema 自写，非讲义实现） |
| 前端 | D9 原文“apps/web（Vue 3 + TypeScript）”五页面，需 Node 20 构建 | 服务端渲染 HTML 构建器（`web/html.py:1,10-18`，含总览/预警记录/统计分析/设备管理/阈值与通知/用户管理六页），无模板引擎、无 Node | 否（同为网页，技术路线不同） |
| 模型导出 | D7“导出→核对→重评→测速”，ONNX/TensorRT，`odp eval`/`odp model bench` | `train_model.py:87` 导出 ONNX（dynamic=False, simplify=False）；`check_model.py:116-132` 用 onnxruntime CPU 核对；无 TensorRT 与测速脚本 | 部分（只做 ONNX 导出与推理核对） |
| 部署 | 教程/指南：uv + `odp` CLI，`odp-api --web apps/web/dist` 监听 127.0.0.1:8000；指南另提边缘设备，具体步骤未核实 | pip + `.venv`；`web/http.py:322` 的 `serve()` 默认 127.0.0.1:8080，进程内启动，无服务化/容器/边缘部署；平台本身能否在本机运行：未核实（无源码） | 否 |

> 说明：表中“讲义原文/证据”列均为对讲义原文的抽取（讲义原文显示）；讲义未给出、也无法从现有文件推断的条目已标“未核实”。

**讲义扩展方向**（已核实）：27 个题目方向、66 个扩展点、12 份样例；建议“底座加四到七个扩展，其中至少一个算法类”，功能模块 5–8 个。与本项目相关的有：跟踪加事件、多边形区域规则、事件级评估、分场景评估、告警规则界面、告警处置闭环、边缘部署/INT8。讲义同时要求写明“底座是课程提供的，不是自己开发”，并提示 Ultralytics 为 AGPL-3.0。

## 3. “采用”清单（真正落到本项目的做法）

1. **检测、几何、状态与编排分层**：`inference.py:47-65` 只把 YOLO 结果转检测框，`scene.py:100-120` 只做区域几何，`state_machine.py:167-328` 是纯函数状态机（不碰帧与 IO），`service.py:1-5,103` 负责单相机线程编排；对应讲义“业务层不直接操作模型张量”的分层。
2. **数据契约与训练闸门**：`dataset_audit.py` 校验 train/val 必需、图/标签配对、YOLO 行合法、类别名必须为 `["flame","person"]`、跨 split 重复图；`training.py` 拒绝无 test 或审计失败的训练，`tests/test_dataset_audit.py` 覆盖。
3. **训练→导出 ONNX→CPU 自检闭环**：`scripts/train_model.py:87` 导出 ONNX 并写 `test_metrics.json`；`scripts/check_model.py:116-132` 导出后立即用 onnxruntime CPU 跑一次并打印耗时，对应讲义“先原生权重、确有需要再导出”的节流思路。
4. **摄像头失效不当作安全**：`health.py:27-46` 检测黑帧、冻结帧与分辨率异常；`state_machine.py:224-243,312-328` 在无效帧下挂起而非解除已激活告警；`service.py:257` 的 worker 把任何异常转为显式 fault。
5. **归一化多边形灶台区域 + 火焰框中心/人体框底边中点**：`calibrate_zone.py:85-88` 鼠标点选后写回归一化坐标，判定时火焰用框中心、人用框底边中点，减少地面误判，对应扩展“多边形区域规则”。
6. **告警处置闭环与本地持久化**：`evaluator.py:1-5,53` 将风险流切成“一次离人事件”，`notifier.py:1-6,117` 把本地声音、页面弹窗、webhook/邮件放在后台线程并逐次记入通知投递表，`service.py:486` 支持事件确认，`service.py:148` 允许运行时更新三级阈值——对应“告警处置闭环”“告警规则界面”。

**仅文档层面借鉴、代码未实现**：跟踪 + 事件（无 tracker）、事件级 precision/recall 指标评估（`evaluator.py` 是事件记录器，不做指标计算）、平台式扩展注册机制。

## 4. “明确不采用”清单（逐条理由）

1. **ODPlatform 的 `odp` CLI 与 uv 多包工作区**：本机没有其源码、`pyproject.toml`、`uv.lock`，`odp` 命令从未安装或验证，无法核验行为；uv 工作区还会与现成的 `requirements.lock.txt` + pip 流程形成两套依赖管理，只保留其“分层/注册表”的思想。
2. **Vue 3 + TypeScript 前端与 Node 构建链**：单机毕设用服务端渲染页面即可满足，引入 Node 20、npm 构建与前后端联调会显著扩大构建与演示成本；现有 `web/html.py` 已定义六个页面导航与页面构建器。
3. **FastAPI 服务化与 `/api/v1` REST 分层**：本项目改用标准库 WSGI + 服务端渲染页面，鉴权、CSRF 与错误页自行实现，避免框架版本锁定与前后端分离的接口维护；单机进程内调用已够用，不需要独立 API 服务与 CORS 配置。
4. **PySide6 桌面壳**：Qt 依赖与打包成本高于收益，浏览器访问本机服务更易演示与迭代。
5. **TensorRT/INT8 量化与边缘设备部署**：需要 TensorRT 引擎与目标硬件，RTX 4060 Laptop 8GB 上的收益未测；引擎与驱动/模型版本强绑定，答辩机器不可复现，ONNX CPU 已满足实时性验证。
6. **平台的账号/角色体系与平台表结构（records/batches/alarm_events/alert_rules/users）**：与平台后端会话体系绑定，无法脱离平台核验；本项目单机部署，本地账号由 `auth.py` 独立实现（PBKDF2 会话）。另：讲义数据只让 Web 端本机访问，本项目默认不保存视频帧；其 Ultralytics 为 AGPL-3.0，公开部署前需评估许可证。

## 5. 与讲义的差异声明（可直接放进论文）

本项目未基于 ODPlatform 实现，未复用其源码，也不依赖其运行环境。讲义仅作参考，未取得源码，未执行其命令行工具。系统采用 Python 3.13、YOLO11n、OpenCV：检测火焰与人体，完成取帧、区域判定与本地显示；多帧去抖投票、帧健康检查与五态状态机均自行实现，事件与通知写入本地 SQLite，保留 CSV 兼容，并触发本机提示音。界面为自写 WSGI 网页，服务端渲染，未使用 FastAPI、Vue 或 Node。上述模块未复用讲义代码，不依赖其服务、数据库或前端工程。

## 6. 可核验证据清单

1. `ODPlatform两份讲义评审与灶台毕设建议.md:13-16`：两份讲义定位；目录中无平台 `pyproject.toml`/`uv.lock`/`src/odplatform`，`odp` 未在本机验证。
2. 同上 `:30`（D7 原生优先、确有需要再 ONNX）、`:38-40`（三处改造）、`:58-65`（六项扩展与六张表建议）、`:86`（YOLO11n 基线）、`:101`（适配器示例路径）、`:107-108`（RTX 4060 Laptop 8GB 与准备度）。
3. `DeepSeek执行任务书-毕业设计.md:38`：阶段 A 要求“HTML 只作工程参考，未取得并核验源码不得说已基于 ODPlatform 实现”。
4. `ODPlatform_项目教程(1).html`：D0 章（Python 3.12.3、uv 同步）、D7 章（ultralytics 8.4.237/onnx 1.23.2、ONNX/TensorRT、测速）、D9 桌面端（PySide6）与 Web 端（FastAPI、Vue 3、SQLite、本机访问、Node 20）。单文件 HTML，按章节名引用，不按行号。
5. `ODPlatform_毕设扩展指南(1).html`：开头（27 方向/66 扩展/12 样例、“底座 + 4~7 扩展、至少一个算法类”、三条底线）与数据库章节（单机 SQLite 首选）；部署/INT8 扩展见其扩展清单。
6. `stove_guard/src/stove_guard/state_machine.py:19-47`（五态与标签）、`:133-164`（三级阈值与恢复确认）、`:214-328`（纯函数更新与故障挂起）；`filters.py:13-56`（滑动窗口投票）；`health.py:27-46`（黑帧/冻结阈值）。
7. `stove_guard/src/stove_guard/risk.py:21-27`（历史五态名）、`:54-95`（委托 state_machine 的兼容适配器）。
8. `stove_guard/src/stove_guard/scene.py:30-63`（归一化多边形）、`:100-120`（火焰中心/人体框底边中点判定）。
9. `stove_guard/src/stove_guard/inference.py:30-44`（类别 ID 解析）、`:47-65`（YOLO 结果转检测框）；`detector.py:1-9`（自训练权重与 COCO 回退两后端）；`temporal.py:1-8`（健康检查→检测→去抖的单帧管线）。
10. `stove_guard/src/stove_guard/web/http.py:1-4`（“No third-party framework”）、`:80-127`（请求/会话/CSRF）、`:312-327`（线程化 WSGI 服务）；`web/html.py:1,10-18`（服务端 HTML 构建器与六页导航）。
11. `stove_guard/src/stove_guard/service.py:1-5,103`（MonitorService 单相机 worker）；`evaluator.py:1-5,53`（EpisodeRecorder）；`notifier.py:1-6,117`（声音/页面/webhook/邮件与投递记录）；`storage.py:23-132`（SQLite schema）、`:177`（Storage 类）。
12. `stove_guard/scripts/train_model.py:87`（ONNX 导出）、`scripts/check_model.py:116-132`（onnxruntime 核对）、`src/stove_guard/dataset_audit.py`（数据审计与类别名校验）、`src/stove_guard/training.py`（test split 闸门）、`scripts/calibrate_zone.py:85-88`（归一化坐标写回）。
13. `stove_guard/.venv/pyvenv.cfg`（Python 3.13.2）、`stove_guard/pyproject.toml:9`（requires-python ≥3.10）、`stove_guard/requirements.lock.txt`（ultralytics 8.4.262、onnxruntime 1.32.0、torch 2.14.1；无 fastapi/uvicorn/vue）。
14. `stove_guard/src/stove_guard/config.py:103-190`（Camera/Detection/Zone/Warning/Privacy/Server/Paths 配置分节；ServerConfig 127.0.0.1:8765；database 默认 outputs/stove_guard.db）、`configs/project.yaml:20-34`（区域、阈值、事件日志与隐私开关）。
15. HTML 核实方式：PowerShell 去 `script/style`、去标签后抽取标题与正文片段（每篇 ≤12000 字符），未整篇读入；抽不到的细节（如平台内部实现、真实部署脚本）一律标“未核实”，不作推断。
