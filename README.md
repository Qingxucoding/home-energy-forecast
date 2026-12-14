# 家庭日前用电预测

庞子良（Ziliang Pang）的个人时序预测项目。每天在电表数据源时钟 00:00 发报，用过去 168 小时的用电和已知日历信息预测接下来 24 小时的逐小时用电量及日总量。项目在同一批住户和时间窗口上做配对比较，检验固定日总量后的曲线混合是否有收益，以及将 LSTM 输出分解为日总量与小时份额能否降低误差。

[英文研究报告](docs/REPORT.md) · [附录 A–D](docs/APPENDICES.md) · [项目记录](docs/PROJECT_RECORD.md) · [验证记录](docs/VERIFICATION.md) · [离线演示](demo/index.html)

## 个人贡献

- 主导研究问题、数据清洗与时间切分口径，并以逐户从 218 个季节规则和岭回归配置中选出的最优候选作为强基线。用等户权重和七日日期区块配对重采样评估小时 MAE，同时核对小时 RMSE、日总量 MAE 与分组差异。见[评价协议](docs/REPORT.md#3-data-and-evaluation-protocol)。
- 主导 H33 固定总量消融。在 ExtraTrees 条件绝对误差分配和梯度提升树日总量估计得到的 H23 预测上，混入 20% 缩放至相同日总量的基线曲线。以 H23 为对照量化曲线混合的增量，以 218 强基线衡量完整方案的效果。见[方法](docs/REPORT.md#4-methods)。
- 主导直接与分解式 LSTM 的配对实验，控制编码器、输入与训练损失，并将开发结果与独立复验分别报告。负责结果解释和报告结论。见[结果与消融](docs/REPORT.md#5-results-and-ablations)。

正式多户数据来自 UK Power Networks 的 Low Carbon London 试验。G3、H23、H31 是项目内较早的方案。Agent 工具协助数据处理与训练代码编写和调试、HPC 作业提交跟踪及复算整理，研究设计和结果解释由本人主导。见[数据来源](docs/DATA.md)及 [AI 使用说明](docs/REPORT.md#ai-tool-use-statement)。

## 实验结果

| H33 评价组 | 住户 / 有效起点 | 相对同批 218 的小时 MAE 改善（95% 区间） | 相对同总量 H23 的改善 |
| --- | ---: | ---: | ---: |
| 初始独立测试 | 8 / 1,252 | 5.53%（4.41%–6.48%） | 0.296% |
| H34 独立批 | 8 / 1,266 | 4.93%（4.14%–5.68%） | 0.941% |
| H36 独立批 | 8 / 1,180 | 3.45%（2.15%–4.92%） | 0.935% |

各户先算相对误差变化，再对住户等权平均。区间基于七日配对日期区块，在已评分住户内刻画日期波动。三个独立批次均来自同一数据源。初始批剔除改善最大的住户后，七户等权改善为 3.51%。见[结果数据](evidence/h33-batches.json)及[敏感性分析](docs/APPENDICES.md#appendix-b-interval-sensitivity-and-household-composition)。

![H33 在三批独立测试中相对 218 和 H23 的小时 MAE 改善及区间](docs/figures/fig2-h33-en.svg)

H36 分解式 LSTM 相对直接 LSTM 的小时 MAE 在开发 16 户中降低 **0.46%**，在独立 8 户中增加 **0.28%**，改善率的 95% 区间为 **−0.77% 至 +0.20%**。独立组相对 218 的小时 MAE 点估计改善 2.04%，小时 RMSE 和日总量 MAE 分别增加 5.42% 和 18.01%。见[开发组结果](evidence/h36-development.json)、[独立组结果](evidence/h36-independent.json)及[误差分解](evidence/h36-decomposition.json)。

## 本地运行

用浏览器打开下载后的 `demo/index.html`。上方指标来自首批归档汇总，下方用电曲线、预测起点和目标均为合成样例。演示可切换样例、起点及随机种子，核对 80:20 混合、日总量守恒并导出 24 行 CSV。

在 Python 3.12 虚拟环境中安装[锁定依赖](requirements.lock.txt)，并使用 Node.js 20 或更高版本，在仓库根目录执行：

```sh
python -m pip install -r requirements.lock.txt
python -m pytest -q tests/test_action3_data_audit.py tests/test_action4_preprocessing.py tests/test_action5_dataset.py tests/test_action6_forecasting.py
node demo/build-demo.cjs --check
python scripts/check_evidence.py
python scripts/plot_h33_report.py
python scripts/plot_report_figures.py
```

测试覆盖数据审计、预处理、时间切分和传统预测。脚本核查归档聚合值与 18 组合成回放，并将英文统计图重绘到 `build/figures/`。真实冻结模型的逐值回放及 H36 的 GPU 环境要求见[数据与复现前提](docs/DATA.md)。

| 目录 | 内容 |
| --- | --- |
| [src](src/home_energy) / [tests](tests) | 数据归箱、因果填补、时间切分和模型训练代码与测试 |
| [H33](campaigns/h33-fixed20-confirmation/code) / [H36](campaigns/h36-lstm-development/code) | 固定总量混合、LSTM 输出头和阶段评估 |
| [configs](configs) / [evidence](evidence) | 公开协议摘要与汇总指标 |
| [docs/figures](docs/figures) / [scripts](scripts) | 英文报告矢量图、流程图源文件及统计图复绘脚本 |
| [H33-v1.0](deliveries/H33-v1.0/README.md) | 冻结回放入口、资产依赖和授权环境说明 |

公开范围与材料索引见[归档说明](docs/ARCHIVE.md)及[文件清单](FILES.tsv)。
