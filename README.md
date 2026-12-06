# 家庭日前用电预测

每天在数据源时钟 00:00 发报，用过去 168 小时的用电和已知日历特征预测接下来 24 小时的用电量及日总量。冻结方案 **H33-v1.0** 将 H23 曲线与同总量的参考曲线按 80:20 混合，使小时形状的变化可与日总量的变化分开评估。

[完整 Markdown 报告审阅稿](docs/论文写作/report.md) · [离线演示](demo/index.html) · [数据与完整复现前提](docs/DATA.md) · [归档与分发清单](docs/ARCHIVE.md)

![H33 日总量与小时分配流程](docs/论文写作/报告图表补充_20261203/a_h33_method.png)

## 冻结结果

| 比较 | 有效起点 | 相对同批 218 的等户小时 MAE 改善 |
| --- | ---: | ---: |
| H33 原验收八户 | 1,252 | 5.53% |
| H34 独立批中的 H33 | 1,266 | 4.93% |
| H36 独立批中的 H33 | 1,180 | 3.45% |

原验收达到预登记的 5% 点估计门槛。H36 的分解式 LSTM 在 16 户开发组相对 218 改善 11.87%，在独立八户中改善 2.04%，同时小时 RMSE 增加 5.42%、日总量 MAE 增加 18.01%，按独立未通过归档。上述结果采用对应时段和住户的配对比较。已评分批次永久标记为已曝光。[H33 汇总](evidence/h33-batches.json) · [H36 独立结果](evidence/h36-independent.json)

![H33 在三批独立评价中的小时 MAE 改善与区间](docs/论文写作/论文收尾评估_20261204/h33_across_batches.png)

## 最小回放

用浏览器打开下载到本地的 `demo/index.html`。可以切换合成样例、起点和种子，逐小时对照六条曲线，检查日总量和导出 24 行 CSV。顶部显示原验收聚合结果，下方所有时间序列由样例脚本生成。

使用 Node.js 20 或更高版本与 Python 3.12，从仓库根目录运行：

```sh
node demo/build-demo.cjs --check
python scripts/check_evidence.py
```

用 `node demo/build-demo.cjs` 可重建离线 HTML。校验脚本用随包聚合结果核对三批 H33、H36 负结果、缺测汇总及 18 组合成预测的固定 20% 混合与日总量守恒。

## 测试和图表

用 Python 3.12 虚拟环境安装 [依赖锁](requirements.lock.txt)。图表需要等线、Noto Sans CJK 等中文字体，或用 `TOPIC7_CJK_FONT` 指定字体文件。

```sh
python -m pip install -r requirements.lock.txt
python -m pytest -q tests/test_action3_data_audit.py tests/test_action4_preprocessing.py tests/test_action5_dataset.py tests/test_action6_forecasting.py
python scripts/plot_h33_method.py
python scripts/plot_lstm_heads.py
python scripts/plot_cross_batch.py
python scripts/plot_lstm.py
python scripts/plot_aggregate_slices.py
```

图表生成到 `build/figures/`。归档报告沿用原图字节，复绘可能因字体和绘图库版本出现样式差异。操作界面见[合成演示截图](demo/preview.png)。[打包验证记录](docs/VERIFICATION.md)

## 目录与实验入口

| 路径 | 内容 |
| --- | --- |
| [src](src/topic7_energy) 与 [tests](tests) | 数据归箱、因果填补、时间切分、基线和 LSTM 阶段代码及测试 |
| [H33](campaigns/20261202_topic7_fixed20_confirmation_75/code) | 固定混合、预测阶段与历史评价代码 |
| [H36](campaigns/20261204_topic7_lstm_output_head_dev_80/code/train.py) | 直接与分解式 LSTM 的输出头及开发阶段实现 |
| [configs](configs) 与 [evidence](evidence) | 去除住户列表的协议摘要、冻结验收和可分发聚合指标 |
| [H33 冻结回放](deliveries/H33-v1.0/README.md) | 原回放入口、资产依赖与授权环境说明 |

从已提交的合成样例和聚合结果可完成本地验证。原模型的逐值回放使用校内冻结资产与原始承诺文件，详见[完整复现前提](docs/DATA.md)。
