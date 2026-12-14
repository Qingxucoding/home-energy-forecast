# 数据、依赖和完整复现前提

## Low Carbon London

正式多户实验使用 UK Power Networks 的 *SmartMeter Energy Consumption Data in London Households*。从 [London Datastore 数据发布页](https://data.london.gov.uk/dataset/smartmeter-energy-consumption-data-in-london-households-vqm0d) 取得 `LCL-FullData.zip`。发布页将数据标为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。H33 原批登记的项目侧 SHA-256 为：

```text
68a35598cc8e70898a7651c482216fb096a0a6910c2d180c616632dfc7a9b014
```

项目按源时钟将半小时标签解释为区间结束时刻，两个有效半小时读数相加才形成一个有效小时。历史输入只在紧邻的上一小时有真实观测时延用一小时，目标缺测仅标记和排除。每日固定发报，使用发报点之前的 168 小时，目标为随后 24 小时。时间语义、切分和可用性条件见[报告第 3 节](REPORT.md#3-data-and-evaluation-protocol)。

## UCI 单户历史实验

Georges Hebrail 与 Alice Berard 的 *Individual Household Electric Power Consumption*，UCI Machine Learning Repository，DOI 10.24432/C58K54，[发布页](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)，CC BY 4.0。原始 ZIP 和成员文件的项目侧 SHA-256：

| 文件 | SHA-256 |
| --- | --- |
| 发布 ZIP | `9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff` |
| `household_power_consumption.txt` | `4259c9d7ece5dbee9ab8d53682baac68d791c864f0f64a52b4043cb3b90894b7` |

在独立 POSIX 工作目录中，历史 [acquisition](../scripts/acquire_uci235_20261114.py) 和 [audit](../scripts/audit_uci235_20261114.py) 入口使用 [来源配置](../configs/action3_data_source.json)，依次取得官方原件、验证完整性并建立小时预处理所需的清单。完整小时的能量等于 60 个有效分钟平均功率的和除以 60。UCI 资料属于早期单户实验。

## 冻结模型回放

- 本仓库的最小演示可在浏览器和 CPU 环境运行。它使用合成目标及曲线，直接校验固定 20% 混合与日总量守恒。
- 原 H33 回放使用未改动的协议、H31 上游归档、版本锁、许可范围内的训练行和已发报特征、参考预测、模型 checkpoint 与发报承诺；见[原脚本及依赖](../deliveries/H33-v1.0/README.md)。应在有访问权限的校内归档路径复查曾归档的预测。原结果所记录的 72 组回放与本次 18 组合成校验分别计数。
- 原 HPC 环境以 Python 3.12.4、NumPy 1.26.4、pandas 2.3.3 为记录基线。校内环境验收另记录 SciPy 1.17.1、scikit-learn 1.9.1 与 joblib 1.6.0。H36 使用 PyTorch 2.3.0、CUDA 12.1 和 H100。随仓库提供的依赖锁对应本地演示、图表和测试；校内复跑以原作业和模型锁为准。
- 评价遵循预登记八户、承诺预测、一次性评分及永久曝光。继续封存的目标及名单保持在授权位置。仓库中的协议摘要供审阅，原冻结协议供校内逐项核对。
