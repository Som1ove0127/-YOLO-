# 灶安 StoveGuard · Windows 桌面客户端

项目题目为《基于YOLO的灶台离人干烧预警系统的设计与实现》。

## 安装与首次启动

1. 在 Windows x64 上把 `Setup.exe` 和同级的 `StoveGuard` 文件夹放在一起。双击安装程序。当前离线包含 Python、Qt WebEngine、推理库和本地模型，需预留约 5 GB 安装空间。运行需要 Windows .NET Framework 4.x、可用的系统运行库和相应的显卡驱动。安装程序未做代码签名。
2. 安装目标为 `%LOCALAPPDATA%\Programs\StoveGuard`。使用桌面或开始菜单的“灶安 StoveGuard”快捷方式启动。也可从解压目录直接运行 `StoveGuard\StoveGuard.exe`。重复启动会唤起现有窗口。
3. 在新工作目录首次使用时，先为 admin 设置至少 10 位、同时含字母和数字的密码。已有工作目录沿用原账号和密码。网页与桌面窗口各自登录，使用相同权限与数据。
4. 启动时默认待机。在“监测开关”启停监测。“图片检测”可独立运行。“视频分析”提供导入、区域标定、回放和场景仿真。可同时监测实时摄像头并分析一段本地素材，两个入口分别启停。详见[监测与视频分析并行运行](监测与视频分析并行运行.md)。
5. 登录页可选择记住用户名和临时显示密码。取消勾选会立即移除已记住的名称，隐藏窗口后密码重新遮挡。客户端不将密码写入偏好设置，会话 Cookie 不跨客户端重启保留。最小化、收进托盘不会退出账号，共用电脑离开前请退出登录。
6. 窗口底部显示监测状态，登录后可看到本次实际阈值。实时监测与分析的阈值分别标注。模型在检测开始后按需加载，统计每路非仿真源已加载的火焰、人体、锅具能力，首帧到达后才显示就绪。该状态不代表模型精度。仿真、视频结束和故障单独标注。
7. 最小化可收进系统托盘，单击图标返回。客户端自管服务时，已登录管理员可以从托盘确认启停全部启用的监测源。操作通过当前网页会话、原有 CSRF 及管理员路由，并跳转到监测开关页。回放期间也能单独控制监测。普通用户、未登录或使用已有独立服务时只提供页面入口。F5 刷新，Alt+Home 返回总览。
8. 按 Ctrl+, 或点击窗口底部“客户端设置”。可选择关闭时询问、收进托盘或退出，也可设置后台桌面通知。Ctrl+Q 始终请求完全退出，监测或分析运行时会再次确认。没有可用托盘时不会隐藏窗口。正常退出后下次启动恢复窗口位置和大小。
9. Windows 安装版可选“登录 Windows 时打开灶安”，默认关闭。此设置仅用于当前 Windows 用户，使用当前用户 Run 项，不自动登录、不自动启动摄像头。源码运行和便携版不提供该选项。“关于灶安”显示版本、项目题目和服务归属。

## 服务与数据

- 桌面端通过 PySide6 和 Qt WebEngine 连接本机 127.0.0.1 的 8765 端口。无现有服务时由客户端启动，退出时一起停止。最小化不停止监测。后台实时预警可触发托盘通知，实际显示取决于 Windows 通知设置。通知按事件、等级和重复次数去重，静默及豁免期间不弹出，点击通知打开最近一次通知对应的事件。视频与仿真不触发此通知。
- 如果已有本项目网页服务占用该端口，桌面端连接已有服务，沿用其声音和监测状态。退出桌面不会停止原服务。此模式由原服务负责提醒，桌面端不再独立发送托盘预警。若已启动的服务使用了 `--no-sound`，需先停止它再由桌面端启动以启用声音。
- 新安装的数据默认放在 `%LOCALAPPDATA%\StoveGuard\data`。在本项目的 `build\windows` 内安装时，如发现已有 `outputs\handoff-preview` 且尚无独立数据库，安装程序会在 `%LOCALAPPDATA%\StoveGuard\workspace.txt` 记下原工作目录。迁移时退出程序、备份整个运行目录，核对视频路径并更新该文件。路径失效时会提示错误。
- 个人视频、账号、事件记录、项目数据库和截图不随安装包分发。安装包仅供本机使用，跨机分发前需核对模型、数据及依赖的许可。仓库只保存源码和构建说明，权重需在本地准备。
- 更新前先从托盘退出，再运行新版安装程序。新版安装完成后，在 Windows 设置的“应用 → 已安装的应用”中找到“灶安 StoveGuard”，可确认卸载。卸载程序按构建时嵌入的文件清单移除程序，清理指向本程序的快捷方式和开机启动项，保留工作目录、数据、客户端偏好、维护工具及清单外文件。启动错误可查 `%LOCALAPPDATA%\StoveGuard\startup-error.log`。

## 语音与视觉提示

实时预警通过 Windows 中文语音合成播报级别、当前离人时长和处置建议。请在系统设置中检查本机通知对象及音量，可用“试听本机语音”检查中文语音包和扬声器。合成失败时实际预警尝试使用蜂鸣。静音、确认静默和限时豁免继续生效，浏览器只做视觉提醒。录像或仿真语音默认关闭，打开后播报会标明来源。语音和网络通知各有独立队列。

红色框标识火焰，绿色标识人员，蓝色标识锅具。风险等级由灶台区内的火焰、作业区人员状态和持续时间决定。系统不直接测量锅内液位或温度。

## 从源码运行或构建

在 `stove_guard` 下使用项目专用的 Windows x64 Python 3.13 虚拟环境。先完成基础依赖和 PyTorch 安装，再执行以下命令。构建程序会复制专用环境中的运行库，请勿使用混有其他项目的环境。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt
.\.venv\Scripts\python.exe desktop\desktop.pyw
```

完整打包需要本地火焰 R13、V7，锅具 R15、V2，人体 yolo11n 权重和 Windows .NET Framework 的 64 位 csc.exe。模型相对路径见 `src/stove_guard/profiles.py` 和 `scripts/build_windows.py`。构建到新目录时执行完整构建。仅修改项目源码且依赖不变时可追加 `--part app`。

```powershell
.\.venv\Scripts\python.exe scripts\build_windows.py
.\.venv\Scripts\python.exe -m pytest -q tests/test_desktop.py
```

输出在 `build\windows`。已有管理员账号且桌面端未启动时，执行下列命令可检查登录页是否能被内嵌浏览器加载。退出码 0 表示成功。此检查不包含登录后操作、音频播放或模型精度评估。

```powershell
(Start-Process .\build\windows\StoveGuard\StoveGuard.exe -ArgumentList '--smoke-test' -WindowStyle Hidden -Wait -PassThru).ExitCode
```

## 桌面专项检查

在 Windows 图形会话下运行以下命令。窗口脚本使用独立的临时目录、账号、仿真源和随机端口，输出在 `outputs/desktop-check`。检查登录失败重试、角色、记住与清除用户名、设置与托盘恢复、受权限控制的启停操作。托盘可用时替换通知发送方法并触发点击信号，验证去重和页面跳转。该检查不证明 Windows 实际弹窗送达。

```powershell
.\.venv\Scripts\python.exe tests/desktop_flow.py
.\build\windows\StoveGuard\runtime\python.exe -I -B tests/desktop_flow.py build/windows/StoveGuard
powershell.exe -NoProfile -File tests/desktop_installer.ps1
```

安装检查在临时目录中编译带小型清单的安装器并调用文件复制与卸载逻辑，保留一份清单外测试数据库。不会对已安装的客户端执行卸载。启动项生效、Windows 通知送达及跨机部署需在对应 Windows 环境中单独验证。
