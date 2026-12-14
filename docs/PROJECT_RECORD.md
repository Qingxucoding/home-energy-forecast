# 项目记录

家庭日前用电预测是庞子良（Ziliang Pang）的个人项目。作者负责研究问题、数据定义、分析方法、结果解释、结论和文献核验。两项主要工作是 H33 的固定日总量混合消融，以及直接 LSTM 和分解式 LSTM 的匹配评估。AI agent 协助编写和调试数据处理及模型训练代码、提交和跟踪 HPC 作业、整理运行记录与复算结果。完整披露见[报告](REPORT.md#ai-tool-use-statement)。

正式实验的智能电表数据由 UK Power Networks 发布。早期单户探索使用 UCI Individual Household Electric Power Consumption 数据。G3、H23 和 H31 是项目演进中的既有对照。ExtraTrees、梯度提升树和 LSTM 使用既有模型方法，引用见[报告参考文献](REPORT.md#references)。本仓库的打包提交记录了公开分发内容，具体模块的编写归属需结合原工程记录核对。

| 日期 | 节点 | 证据 |
| --- | --- | --- |
| 2026-11 | 数据审计、小时预处理及基线协议 | [配置](../configs) · [数据与复现前提](DATA.md) |
| 2026-12-02 | H33-v1.0 冻结 | [交付说明](../deliveries/H33-v1.0/README.md) · [首批聚合](../evidence/h33-acceptance.json) |
| 2026-12-06 | 仓库公开，整理为独立项目 | [GitHub 仓库](https://github.com/Qingxucoding/home-energy-forecast) · [PR #1](https://github.com/Qingxucoding/home-energy-forecast/pull/1) |
| 2026-12-10 | 英文研究报告封存 | [公开报告](REPORT.md) · [附录 A–D](APPENDICES.md) |
| 2026-12-14 | 补充报告终稿、附录和复绘入口 | [PR #1](https://github.com/Qingxucoding/home-energy-forecast/pull/1) · [验证记录](VERIFICATION.md) · [文件索引](../FILES.tsv) |

模型状态以归档实验为准。H33-v1.0 为冻结方案。H36 的开发优势未在独立八户中复现，保留其历史评估与误差分解。公开材料可复核聚合结果和合成演示，真实预测逐值回放需访问受控资产。
截至 2026-12-14，仓库公开，默认分支为 main。本次更新位于 portfolio/project-naming，由 PR #1 提交至 main 审阅。
