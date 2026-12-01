# 全部实验索引：第1–15轮

**展示时使用[当前 setup](modeling.md#current-adopted-setup--use-this-for-the-presentation)：**
赔率修正层拟合 2021–2022 的 4,854 场，2023 的 2,588 场是反复使用的开发集。
当前赔率模型尚未完成最终评估；main 中已有其他历史模型的评估产物。
下面各轮“封存”“未采用”的记录按当时状态保留，不能代替当前模型说明。

**当前项目采用版本（2026-11-30 用户决定）：** 原始开盘＋历史修正
`history_linear_C0.03_alpha1`（C=.03、alpha=1），2023 为 68.01%。
[模型权重、预测及重放说明](../models/adopted_opening_history/README.md) 已直接保存到 Git。
这是查看开发结果后的明确采用决定；下文“未选中”描述原实验门槛的历史状态，
不再代表当前项目使用状态。原结果、负对照与最终测试封存均保留。

**2026-11-30 独立审查复算补充。** Claude 的核心改判数和诊断系数复现；
39 个验收检查中 38 个通过，2013 排名准确率的四舍五入存在一项小差异。
另保留热门分档率与随机化诊断未完全复现的差异。
原开盘分支保留基准仍是原始赔率；pooled 冻结探索在 2023 净多对 5 场，
事后最高历史修正净多对 32 场，但其 2021H2/2022/2023 合计净少 18 场，
三段 log loss 均较差。不能只报 68.01% 为稳定提升。
[完整回应与数值产物](../reviews/independent_review_20261130/README.md)。

当前报告优先同时给出同年相对排名的准确率提升、与开盘赔率的 loss 差距；
以下是补充视图，原始分数、角色与归档保持不变。loss 差正值表示较差，
历史与赔率的差距描述不同信息条件，不视为同输入算法比较。

| 年份及方案 | 准确率 | 相对排名提升（百分点） | 与开盘赔率 log loss 差 |
| --- | ---: | ---: | ---: |
| 2022 R4 | 67.13% | +2.690 | +.014319 |
| 2022 原始开盘赔率 | 68.83% | +4.391 | 0 |
| 2022 历史修正候选 | 67.29% | +2.848 | +.010961 |
| 2023 R4 | 65.53% | +2.164 | +.017824 |
| 2023 原始开盘赔率 | 66.77% | +3.400 | 0 |
| 2023 历史修正候选 | 68.01% | +4.637 | +.005140 |

70% 开放式搜索仍按 11 月 29 日决定停止。年度难度和反复选择使固定百分比
不适合作为继续调参的触发条件；这不证明 70% 不可能。本次未启动近期信息实验，
未解封最终测试；未经显著确认也不等于已经证明没有效果。
后续 [Marathon 固定对照](../reviews/multibook_archive_20261130/README.md) 和
[残差敏感性](../reviews/opening_residual_sensitivity_20261130/analysis.ipynb) 另有记录，
两者都不改变 2023 已被反复查看的事实。

**收尾决定：2026-11-29，用户决定停止继续实验，将现有全部实验结果交付Git。** 本索引整理已完成工作，不启动新拟合，不把停止研究写成达成70%目标。旧报告中“继续优化”“goal active”等文字是当时的历史状态；本条记录本次收尾决定。

**2026-11-30 补充：** 用户要求复核68.83%对应的赔率规则，已完成[同年同队列复算](../reviews/market_baseline_20261130/README.md)，没有新训练或开启最终测试。原始开盘赔率在2022为68.83%、2023为66.77%，两个年份的准确率和log loss都优于同年的R4。它本来就是市场分支保留基准；R4仅是纯历史推荐。这个追加复核通过[PR #7](https://github.com/Jerry-111/atp-match-prediction/pull/7)单独保存在Git，不改写11月29日发布的原始归档。

固定2023完整队列为2,588场，分类阈值为0.5；70%至少需要1,812场正确。**目标未达成，也没有建立SOTA结论。** 2024–2025最终测试仍封存，不能把反复查看过的2023称为独立最终测试。各轮有失败、无改善、来源限制和事后探索，均保留。

| 交付时应区分的结果 | 2023正确数 / 2,588 | 准确率 | log loss | 地位与信息条件 |
| --- | ---: | ---: | ---: | --- |
| R4 `add_age_spline_C0.01` | 1,696 | 65.53% | 0.609407 | 保留的正式历史推荐；原T−21条件 |
| R8 opening `raw_market` | 1,728 | 66.77% | 0.591583 | 含本场开盘赔率的分支保留基准；缺失报价回退R4 |
| R5 `accuracy_grid_blend` | 1,715 | 66.27% | 0.609871 | 既有最佳纯历史准确率探索，尚差97场；未取代R4 |
| R7 `market_lambda1` | 1,712 | 66.15% | 0.604599 | 训练期用市场监督，推断用历史输入；单独信息分支 |
| R8 `history_linear_C0.03_alpha1` | 1,760 | 68.01% | 0.596723 | 当前开盘报价加历史修正，未被选中的观察结果；尚差52场 |
| `raw_market` | 1,752 | 67.70% | 0.587691 | 当前末盘报价优先，缺失用开盘或R4回退；不是纯历史模型 |

原归档条目可在[最后一轮统一对比CSV](../results/round15/overview_comparison.csv)核对；新增原始开盘赔率行见[本次复算表](../reviews/market_baseline_20261130/comparison.csv)。纯历史保留推荐的依据以[R4冻结选择](../results/round4/frozen_selection.json)为准；后续“early选择”“pooled选择”“2023最佳观察值”和“最终保留推荐”不能互换。R9等部分独立分支曾通过其复用的开发期门槛，并不表示整个项目正式模型被统一替换。

## 每轮报告与已执行notebook

下列主notebook均已保存执行结果。括号为已执行代码单元数/总代码单元数；本索引创建时逐一检查，均无error输出。这是交付文件核验，不是重新执行模型。R1的HTML同时包含原分析notebook与追加建模部分。

| 轮次 | 内容 | 入口报告 | 已执行notebook | 静态HTML |
| --- | --- | --- | --- | --- |
| 1 | 排名、原八特征组合、Elo、扩展历史模型及集成 | [报告](../results/modeling/report_summary.md) | [modeling.ipynb](../modeling.ipynb)（5/5） | [workbook.html](../workbook.html) |
| 2 | 动态评级、技术统计与有限结构扩展 | [报告](../results/round2/report_summary.md) | [round2.ipynb](../round2.ipynb)（5/5） | [HTML](../round2.html) |
| 3 | 扩大2009起训练历史与赛制控制 | [报告](../results/round3/report_summary.md) | [round3.ipynb](../round3.ipynb)（5/5） | [HTML](../round3.html) |
| 4 | 论文启发的加权Elo、网络、逐分概率、年龄及积分 | [报告](../results/round4/report_summary.md) | [round4.ipynb](../round4.ipynb)（4/4） | [HTML](../round4.html) |
| 5 | 跨级别历史、技术组成、准确率目标；市场另列 | [总览](../results/round5/overview.md) | [历史](../round5.ipynb)（4/4）；[市场](../round5_market.ipynb)（4/4） | [历史](../round5.html)；[市场](../round5_market.html) |
| 6 | 扩展历史、破发点、排名轨迹、监督迁移及概率对照 | [总览](../results/round6/overview.md) | [round6.ipynb](../round6.ipynb)（4/4） | [HTML](../round6.html) |
| 7 | 表格基础模型、细粒度结果监督、市场蒸馏、本届早轮状态 | [总览](../results/round7/overview.md) | [round7.ipynb](../round7.ipynb)（4/4） | [HTML](../round7.html) |
| 8 | 联合发接发、赛事环境、历史市场图、当前价格残差 | [总览](../results/round8/overview.md) | [round8.ipynb](../round8.ipynb)（3/3） | [HTML](../round8.html) |
| 9 | 全量神经网络、比赛风格相互作用、历史GRU与匹配控制 | [总览](../results/round9/overview.md) | [round9.ipynb](../round9.ipynb)（3/3） | [HTML](../round9.html) |
| 10 | 诚实内层条件混合、历史RET状态及普通inactivity控制 | [总览](../results/round10/overview.md) | [round10.ipynb](../round10.ipynb)（3/3） | [HTML](../round10.html) |
| 11 | 有限官方完成证据支持的近期赛事刷新 | [总览](../results/round11/overview.md) | [round11.ipynb](../round11.ipynb)（3/3） | [HTML](../round11.html) |
| 12 | 条件二元球员残差状态 | [总览](../results/round12/overview.md) | [round12.ipynb](../round12.ipynb)（3/3） | [HTML](../round12.html) |
| 13 | 已T−21合格历史中的淘汰赛轮次重放 | [总览](../results/round13/overview.md) | [round13.ipynb](../round13.ipynb)（3/3） | [HTML](../round13.html) |
| 14 | 历史MCP快照、chart曝光与发布的发球方向组成 | [总览](../results/round14/overview.md) | [round14.ipynb](../round14.ipynb)（3/3） | [HTML](../round14.html) |
| 15 | 无序盘组成、真实盘序及固定伪盘序控制 | [总览](../results/round15/overview.md) | [round15.ipynb](../round15.ipynb)（3/3） | [HTML](../round15.html) |

## 协议、结果、审计与复跑入口

结果目录保留比较表、逐场概率、前推分数、冻结选择及适用的来源清单。**第1–3轮没有与后续轮次同名的独立`artifact_audit.json`**；表中如实链接其选择/汇总记录，不将其冒称后来的完整独立产物审计。第5–10轮多分支审计见下一表。

| 轮次 | 协议 / 设计 | 结果与选择目录 | 审计 / 当时记录 | 复跑说明 |
| --- | --- | --- | --- | --- |
| 1 | [初始建模协议](modeling.md#decisions-frozen-before-the-new-validation-scores) | [modeling](../results/modeling/) | [冻结选择](../results/modeling/frozen_selection.json)；[汇总](../results/modeling/summary.json) | [原模型与报告](modeling.md#reproduce) |
| 2 | [协议](research/round2_protocol.md) | [round2](../results/round2/) | [冻结选择](../results/round2/frozen_selection.json)；[汇总](../results/round2/summary.json) | [R2–4命令](modeling.md#follow-up-paper-experiments) |
| 3 | [协议](research/round3_protocol.md) | [round3](../results/round3/) | [冻结选择](../results/round3/frozen_selection.json)；[汇总](../results/round3/summary.json) | [R2–4命令](modeling.md#follow-up-paper-experiments) |
| 4 | [协议](research/round4_protocol.md) | [round4](../results/round4/) | [模型审计](../results/round4/artifact_audit.json) | [R2–4命令与R4推断](modeling.md#follow-up-paper-experiments) |
| 5 | [历史协议](research/round5_protocol.md)；[市场协议](research/round5_market_protocol.md) | [round5](../results/round5/) | [主模型审计](../results/round5/artifact_audit.json)；分支见下 | [命令与推断](modeling.md#accuracy-focused-fifth-round) |
| 6 | [协议](research/round6_protocol.md) | [round6](../results/round6/) | [主模型审计](../results/round6/artifact_audit.json)；[来源审计](../results/round6/source_audit.md) | [命令与推断](modeling.md#sixth-round-new-information-and-supervised-transfer) |
| 7 | [协议](research/round7_protocol.md) | [round7](../results/round7/) | 四分支独立审计见下 | [命令及基础模型checkpoint准备](modeling.md#seventh-round-alternative-learning-mechanisms) |
| 8 | [协议](research/round8_protocol.md) | [round8](../results/round8/) | 五个输出分支独立审计见下 | [命令与信息条件](modeling.md#eighth-round-structural-alternatives-and-active-70-goal) |
| 9 | [协议](research/round9_protocol.md) | [round9](../results/round9/) | 三分支独立审计见下 | [命令与隔离Torch环境](modeling.md#ninth-round-full-data-neural-learning-and-matched-history-controls) |
| 10 | [总协议](research/round10_protocol.md)；[混合](research/round10_gating_protocol.md)；[RET](research/round10_retirement_protocol.md) | [round10](../results/round10/) | 混合/RET审计见下 | [命令](modeling.md#tenth-round-honest-conditional-mixtures-and-historical-ret-controls) |
| 11 | [协议](research/round11_freshness_protocol.md) | [freshness](../results/round11/freshness/) | [模型审计](../results/round11/freshness/artifact_audit.json)；[来源资格ledger](../results/round11/completion/qualified_pairs.json) | [命令与已披露selector修正](modeling.md#eleventh-round-bounded-completed-event-freshness) |
| 12 | [协议](research/round12_residual_state_protocol.md) | [residual_state](../results/round12/residual_state/) | [模型审计](../results/round12/residual_state/artifact_audit.json) | [命令与状态推断](modeling.md#twelfth-round-conditional-binary-player-residuals) |
| 13 | [协议](research/round13_ordering_protocol.md) | [ordering](../results/round13/ordering/) | [独立审计](../results/round13/ordering/artifact_audit.json) | [命令与新空输出目录](modeling.md#thirteenth-round-eligible-history-knockout-ordering) |
| 14 | [协议](research/round14_mcp_protocol.md) | [models](../results/round14/models/) | [来源](../results/round14/source_artifact_audit.json)；[语义](../results/round14/semantic_audit.json)；[特征](../results/round14/feature_artifact_audit.json)；[模型](../results/round14/models/artifact_audit.json) | [快照恢复、拟合与推断](modeling.md#fourteenth-round-conditional-historical-serve-directions) |
| 15 | [协议](research/round15_set_order_protocol.md) | [models](../results/round15/models/) | [来源/特征](../results/round15/feature_artifact_audit.json)；[模型](../results/round15/models/artifact_audit.json)；[整体验证](../results/round15/verification.json) | [来源→特征→审计→拟合→审计及推断](modeling.md#fifteenth-round-historical-set-result-paths) |

## 多分支结果与信息条件

“原T−21历史”沿用本项目名义赛事日期的保守惯例，不声称有真实逐场完成时间。训练市场监督、历史市场状态、当前价格、本届先前轮次及有条件近期刷新均标为不同信息条件，不能把分支准确率混为一个纯历史结果。

| 分支 | 信息条件 / 定位 | 报告 | 独立审计 |
| --- | --- | --- | --- |
| R5历史主线 | 原T−21；跨级别与技术组成 | [报告](../results/round5/report_summary.md) | [审计](../results/round5/artifact_audit.json) |
| R5 opening融合 | 当前开盘报价与历史输入 | [报告](../results/round5/market/report_summary.md) | [审计](../results/round5/market/artifact_audit.json) |
| R5 closing融合 | 看过先前2023结果后的自适应晚期报价探索 | [报告](../results/round5/closing_blend/report_summary.md) | [审计](../results/round5/closing_blend/artifact_audit.json) |
| R6主线 | 原T−21；扩展来源、排名轨迹、破发点 | [报告](../results/round6/report_summary.md) | [审计](../results/round6/artifact_audit.json) |
| R6监督迁移 | 原T−21；辅助低级别训练样本与零辅助控制 | [报告](../results/round6/transfer/report_summary.md) | [审计](../results/round6/transfer/artifact_audit.json) |
| R6概率对照 | 原T−21；明确自适应的CV log-loss选择对照 | [报告](../results/round6/probability_control/report_summary.md) | [审计](../results/round6/probability_control/artifact_audit.json) |
| R7基础模型 | 原T−21；TabICLv2 | [报告](../results/round7/foundation/report_summary.md) | [审计](../results/round7/foundation/artifact_audit.json) |
| R7连续结果监督 | 原T−21；历史点/局优势与硬标签控制 | [报告](../results/round7/margin/report_summary.md) | [审计](../results/round7/margin/artifact_audit.json) |
| R7市场蒸馏 | 历史输入，训练期市场teacher | [报告](../results/round7/distillation/report_summary.md) | [审计](../results/round7/distillation/artifact_audit.json) |
| R7赛事状态 | 原T−21加本届本人严格更早轮次；较晚信息 | [报告](../results/round7/event/report_summary.md) | [审计](../results/round7/event/artifact_audit.json) |
| R8联合发接发 | 原T−21；联合对手校正表现 | [报告](../results/round8/joint_points/report_summary.md) | [审计](../results/round8/joint_points/artifact_audit.json) |
| R8环境 | 原T−21；旧赛事环境与球风 | [报告](../results/round8/venue/report_summary.md) | [审计](../results/round8/venue/artifact_audit.json) |
| R8历史市场图 | 历史市场输入T−21；含过去2023市场更新 | [报告](../results/round8/market_graph/report_summary.md) | [模型审计](../results/round8/market_graph/artifact_audit.json)；[时间审计](../results/round8/market_graph/timing_audit.json) |
| R8 opening残差 | 当前开盘报价；独立于纯历史任务 | [报告](../results/round8/market_residual/opening/report_summary.md) | [审计](../results/round8/market_residual/opening/artifact_audit.json) |
| R8 latest残差 | 当前较晚报价；独立于纯历史任务 | [报告](../results/round8/market_residual/latest/report_summary.md) | [审计](../results/round8/market_residual/latest/artifact_audit.json) |
| R9神经网络 | 原T−21；RealMLP及固定混合 | [报告](../results/round9/neural/report_summary.md) | [审计](../results/round9/neural/artifact_audit.json) |
| R9相互作用 | 原T−21；共享球员风格与反对称相互作用 | [报告](../results/round9/matchup/report_summary.md) | [审计](../results/round9/matchup/artifact_audit.json) |
| R9历史序列 | 原T−21；同日分组、GRU/mean/固定扰序控制 | [报告](../results/round9/sequence/report_summary.md) | [模型审计](../results/round9/sequence/artifact_audit.json)；[原始token审计](../results/round9/sequence/source_audit.json) |
| R10条件混合 | 原T−21；诚实内层概率和条件权重 | [报告](../results/round10/gating/report_summary.md) | [审计](../results/round10/gating/artifact_audit.json) |
| R10历史RET | 原T−21；提供方RET状态，不能解释为已核验伤病 | [报告](../results/round10/retirement/report_summary.md) | [模型审计](../results/round10/retirement/artifact_audit.json)；[部分来源证据](../results/round10/retirement/source_feasibility.json) |

R10另有[完成来源可行性预审](../results/round10/completion/source_feasibility.json)，不是一个已评分模型。R11在明确公开时效假设与有限合格赛事对下完成单独试验；没有把所有历史统一缩短lag。R12的[市场迁移可行性](research/round12_market_transfer_feasibility.md)、R13的[MCP历史快照预审](research/mcp_historical_snapshot_feasibility.md)也不是新增拟合分支。MCP后来在R14按公开时点代理与已知provider计数噪声开展有条件试验，不能据审计通过宣称所有逐分计数或Git公开时间获独立认证。

## 如何使用这份交付

先读各轮报告及其信息条件，再看`frozen_selection.json`、`search_registry.json`和逐场预测；表格中同一2023分母并不消除不同信息可得性。审计JSON保留各自范围与限制，不能把“保存模型可精确重载”扩展为“已独立重跑全部优化”或“全部历史原始字段重新验证”。

复跑从[建模说明](modeling.md)对应章节开始，使用指定环境、固定来源SHA与协议SHA；新实验目录要求为空时必须遵守。阅读报告或notebook保存输出不需要重训。不要为浏览交付重新执行[原分析notebook](../analysis.ipynb)中会载入更广年度来源的旧单元；这次交付未打开最终2024–2025 raw。

第15轮最终[验证记录](../results/round15/verification.json)为592 tests、305 subtests及8个可选Torch skip；[环境记录](../results/round15/environment.json)保存实际运行依赖。其16保存模型、完整2,588预测和全部22新字段独立审计通过，35冻结源文件及3输入未改变。此前各轮环境与检查范围仍以本轮各自记录为准，不将最新计数倒写成每轮当时都运行过。

### 模型归档

完整归档入口为[GitHub Release：experiments-r1-r15-2026-11-29](https://github.com/Will7480/atp-match-prediction/releases/tag/experiments-r1-r15-2026-11-29)，
内容清单、SHA、分片恢复与验证命令见[归档说明](archive/README.md)。归档按15轮打包`results`下556个非cache文件，涵盖441个已跟踪文件及115个原本忽略文件。原始大小为5,487,054,247字节，压缩后共3,756,501,335字节、17个分片；R7分为3片，每片不超过1GiB。上传/验证状态以该归档说明及Release实际资产为准，不把来源缓存自动视为本次全部上传内容。

历史测试计数与已保存SHA保留在原验证证据中；若原运行引用的`/tmp`临时日志已消失，不补造日志，也不声称归档含有它们。报告、逐场概率、选择记录、源代码及来源清单可由本索引直接审阅。
