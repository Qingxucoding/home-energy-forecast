# H33-v1.0 冻结回放

冻结日期为 2026 年 12 月 2 日。[原验收聚合](../../evidence/h33-acceptance.json)记录 1,252 个有效起点，小时 MAE 相对同批 218 改善 5.5255%，相对 H31 改善 0.2883%。

[replay.py](replay.py) 保留原回放实现。它从项目根目录相对定位原 `MODEL_LOCK.json`、H33 实际协议、H31 上游 ZIP、训练行、当时发报的特征与预测、joblib 模型和签名承诺。校内原回放核对了 72 组已锁定预测，最大差为 0 kWh。工程复查可在授权项目的完整归档中针对已归档预测使用 `--house`、`--seed`、`--index` 指定样例。务必使用经核验的冻结模型和原环境，joblib 仅加载受信归档。

仓库提供[合成离线回放](../../demo/index.html)和[校验脚本](../../scripts/check_evidence.py)。原 ZIP、逐户实测和逐户预测存于原归档。[分发清单](../../docs/ARCHIVE.md)
