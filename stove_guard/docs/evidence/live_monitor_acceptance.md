# 实时监控改进验收记录

本轮日期为 2026-12-29，使用项目现有 Windows / Python 3.13.2 虚拟环境。模型权重没有替换，本轮没有重新训练模型。

## 自动检查

从 `stove_guard/` 执行下列命令。

```powershell
.\.venv\Scripts\python.exe -m pytest -q --basetemp outputs/pytest-runs/live-monitor-delivery -p no:cacheprovider
.\.venv\Scripts\python.exe -m compileall -q src scripts tests
node --check src/stove_guard/web/static/app.js
.\.venv\Scripts\python.exe scripts/probe_detection_failures.py --help
git diff --check
```

完整 pytest 输出为 `149 passed in 42.19s`，原始输出保存在 [live_monitor_pytest.txt](live_monitor_pytest.txt)。以上检查退出码均为 0。Git 提示 Windows 换行将转换为 CRLF，没有空白错误。

`tests/test_web.py::test_all_pages_render_for_admin` 用本机 HTTP 客户端登录管理员后，逐一验证以下 11 个页面为 200，并检查没有服务器内部错误文本。

| 页面 | 结果 |
| --- | --- |
| `/` | 200 |
| `/images` | 200 |
| `/events` | 200 |
| `/events/1` | 200 |
| `/stats` | 200 |
| `/cameras` | 200 |
| `/settings` | 200 |
| `/models` | 200 |
| `/users` | 200 |
| `/account` | 200 |
| `/help` | 200 |

测试还检查 `/api/state` 为 200。页面检查使用测试数据库与事件夹具，不能代替真实摄像头验收。149 项 pytest 中的 2 项分别调用现有的 7 项和 8 项 Node 前端回归，不重复累计。

新增回归覆盖空帧无固定框、类别颜色、下一帧无目标时框消失、不修改原图缓冲、无效观测隐藏框、标定区域显式开启、脚本目标同步、合成空场景持续更新与真实重复图冻结、逐类置信度过滤、COCO 无关类别过滤，以及图片与实时模型发现规则一致。

## 浏览器实际观察

在本机 `http://127.0.0.1:8765/` 已登录页面完成以下检查。

- 真实 USB 摄像头排列在合成源前面，人体框带 `person` 与百分比，默认没有橙色、绿色标定多边形。
- 停留总览页，两路图像的 blob 地址持续变化，无需切换页面。
- 开启“显示标定区域”后显示灰色虚线。实际 USB 图像为 640 × 480，SVG viewBox 对应 640 × 480。关闭后隐藏。
- 点击单路放大后隐藏其他路与下方统计，按钮 aria-pressed 为 true。按 Escape 恢复并把焦点还给按钮。
- 在 1440 × 1000 下为大画面与右侧处置栏。在 390 × 844 下纵向排布、统计两列、导航可横向滚动，未观察到页面横向溢出。验收后恢复原视口。
- 合成源明确显示脚本画面、SIM 框和场景进度。离人约 28 秒时观察到紧急状态，之后关火恢复。该计时演示使用本机预览的 8／16／24 秒阈值。
- 浏览器 error/warn 日志查询为空。

上述是功能观察记录，没有测量精确浏览器帧率、Lighthouse CLS、Performance 长任务或长时间稳定性。当前帧的无目标清框由回归验证，不能据此声称真实场景不再漏检或误检。

## 模型失败与未通过项

原始诊断见 [model_failure_probe.json](model_failure_probe.json)。已查看的 12 张诊断图含 7 个蓝火目标，两套火焰权重在三个输入尺寸和六个置信度组合下均为 TP 0、FN 7。它们属于开发诊断，不能作为新独立测试。锅具布料误检在三个尺寸下仍有低置信度预测。浏览器还观察到人头被错误识别为锅具，约 49%。

因此实时显示修复已验证，蓝火与锅具模型质量改进尚未通过。本轮没有通过上调阈值隐藏错误，没有把合成画面的脚本框计入模型结果。后续数据复核、分组划分与训练计划见 [实时检测改进与模型迭代方案](../实时检测改进与模型迭代方案.md)。

本机预览把合成源速度由 6 改为 1，使脚本时间与实际离人计时对应。仅修改本机预览数据库，生产默认 60／120／240 秒保持原值。合成绘制器支持按脚本显示锅具，默认既有时间线未增加锅具条件，不能把可配置示意画面当成真实模型检出。
