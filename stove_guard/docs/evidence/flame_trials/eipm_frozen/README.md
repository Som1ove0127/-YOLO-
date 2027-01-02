# E、I、P、M 共用快照训练

当前批次为 `eipm_20270102_144908_144728`，详见[启动参数](plan.json)。四个变体重新从本机 COCO 预训练权重出发，未沿用旧的厨房检查点和优化器。保留 P 的定位损失、E 的轻量增强、I 的中型网络和 M 的定位权重配置。训练轮数、预热和学习率等已调整，和原来的多阶段续训实验分开报告。

1. 在 `stove_guard` 运行 `python scripts/collect_eipm_splits.py`，把工作目录 `data/processed/eipm_v1/flame` 下三个分区的 images 和 labels 独立复制到 `data/frozen/<快照名>/`，跳过加载缓存。原文件不变。每次产生一个新快照。
2. 以相对路径、文件 SHA-256 和标准化配置生成 `manifest.json`，其 SHA-256 写入 `SHA256.txt`。快照文件使用只读属性，目录可以写入运行缓存。当前流程不做划分审查、重复筛查或历史指纹比对。指纹仅标识训练输入，不能证明分区独立性。
3. 对新快照运行 `python scripts/train_eipm.py <快照名>`。队列按 P、E、I、M 串行运行。每个模型最多 40 轮，早停耐心值 10，使用 val 选择权重，test 只封存。Ultralytics 保留自身读取和解析数据所需的处理。
4. `models/runs/<快照名>/` 内保存 plan.json、status.json、各模型日志及其子目录中的 results.csv 和 weights。旧权重保持不变，队列不会部署模型。仅凭本页启动参数无法推断成绩。
