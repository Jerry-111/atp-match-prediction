# 第十三轮：历史淘汰赛轮次更新

在相同T−21历史和完整2,588场2023目标上，按轮次重放的样条模型判对
**1705场（65.881%）**，相对原批量更新模型净变
**-1场**；log loss由 **0.606453** 变为
**0.606509**。没有候选达到1,812场正确，70%目标尚未完成。
本轮最终规则推荐 **previous_probability_recommendation**，为 **1696/2,588**。

## 同一队列的对照

| model | information_regime | correct | accuracy | mean_log_loss | additional_correct_for_70 |
| --- | --- | --- | --- | --- | --- |
| rank_reference | 原T−21历史输入 | 1640 | 0.633694 | 0.629796 | 172 |
| previous_probability_recommendation | 原T−21历史输入 | 1696 | 0.655332 | 0.609407 | 116 |
| old_date_batch | 原T−21历史输入 | 1706 | 0.659196 | 0.606453 | 106 |
| safe_event_round_batch | 原T−21历史输入 | 1705 | 0.658810 | 0.606509 | 107 |
| raw_k32_old_date_batch | 原T−21历史输入 | 1640 | 0.633694 | 0.639146 | 172 |
| raw_k32_safe_event_round_batch | 原T−21历史输入 | 1634 | 0.631376 | 0.640565 | 178 |
| previous_round5_exploration | 原T−21历史输入 | 1715 | 0.662674 | 0.609871 | 97 |
| market_lambda1 | 历史输入；训练期市场监督 | 1712 | 0.661515 | 0.604599 | 100 |
| history_linear_C0.03_alpha1 | 当前开盘价＋T−21历史修正；缺失回退R4 | 1760 | 0.680062 | 0.596723 | 52 |
| raw_market | 当前末盘价优先；缺失用开盘或R4回退 | 1752 | 0.676971 | 0.587691 | 60 |

![第十三轮对比](round13_comparison.png)

市场三行保留其原信息条件与选择身份；最高旧opening+history观察行没有被开发期选择。
排名基准和原始K32也在同一完整比赛集上评价，不能把覆盖或容易子集当作分母。

## 冻结选择和配对变化

2020–2021选择 **safe_event_round_batch**；2022相对R4净变
**+9/2,528**，固定门槛为至少+13且loss增加≤.005。
gate为 **retain_round4**。独立记录的pooled选择
**old_date_batch** 在2023为 **1706场**、
loss **0.606453**。全部选择在2023拟合/评分前写入并绑定哈希。
两条raw K32只作描述性配对，不参与选择；没有混合、K值或阈值搜索。

| candidate | control | candidate_correct | control_correct | net_correct | loss_change | classifications_changed |
| --- | --- | --- | --- | --- | --- | --- |
| safe_event_round_batch | old_date_batch | 1705 | 1706 | -1 | 0.000055 | 5 |
| raw_k32_safe_event_round_batch | raw_k32_old_date_batch | 1634 | 1640 | -6 | 0.001418 | 16 |

完整2020–2022结果见[temporal_cv.csv](ordering/temporal_cv.csv)，全部逐年配对见
[matched_controls.csv](ordering/matched_controls.csv)，日期块区间见
[summary.json](ordering/summary.json)。这些都是多轮搜索后的探索性开发证据，
区间不充分处理跨日期球员相关性，也不校正全部反复搜索。

## 实际改变了什么

原75列advanced block重建最大绝对误差为 **0**；
原控制仍直接使用冻结326列。新分支只替换21列：三组K的整体/场地/收缩/混合Elo差、
K32均值与趋势、两类三个窗口的残差，以及best-of-five×K32。其余305列逐位不变。
两支重新拟合相同199输入、256维样条设计，训练行、C=.01、半衰期3年相同，总计8次拟合。
Glicko、WElo、跨级别和点统计等独立模块继续保留其原定义。

原历史共 **44,164行、1,117个赛事版本**，
其中 **1,112个赛事**使用轮次更新。
RR、未知轮次、同轮重复球员或输球后再进入更晚轮次的事件使用旧批量方式；
同日跨赛事共享球员时全日回退。理由计数为 `{"round_robin_present": 5, "player_repeated_in_round": 5}`。
同一赛事可同时对应多个理由，不能把这些计数相加当作不同赛事数。
同一赛事出现不同日期/场地直接报错，防止未来片段影响较早状态。缺轮次或bye不补造比赛。

轮次提供的是已完赛历史的偏序，**不是真实比赛时间**。所有历史时间仍是原赛事名义日期，
没有缩短21天滞后，没有增加当前赛事结果。期内批量更新本来就是合理模型假设；
本轮不能称为已证明的程序bug修复。相同初始强度的平衡淘汰签表也可以两种更新完全一致。
[一手方法证据与反例](../../docs/research/round13_ordering_evidence.md)解释了这些边界。

## 复跑与核验

在原依赖及R5输入已复建的环境中，使用一个新的输出目录：

```bash
.venv/bin/python -m scripts.train_round_order_round13 --output /tmp/atp-round13-reproduction --approved-protocol-sha256 9e107c27c1859437ecce17595b11bcf40644f2e26d86ec5d4f674f9dc5b6b873
.venv/bin/python -m scripts.audit_round_order_round13 --output /tmp/atp-round13-reproduction
.venv/bin/python -m scripts.report_round13
```

第二条审计新复跑目录；第三条报告命令仍呈现仓库原冻结产物，不自动切换至复跑目录。
既有输出目录非空时拒绝覆盖。
模型位于ordering/model_2020.joblib至model_2023.joblib及frozen_models.joblib；
feature_replacements.npz保留21列可重建输入，权重和此矩阵在本地保存、哈希绑定。
OOF、2023概率、来源策略、冻结选择与报告均完整保留。

仅推断使用`--predict-features`和`--predict-round-features`两个CSV，各须包含相同顺序的
唯一match_id以及326个历史字段。命令不重新优化，也不从目标标签构造特征。
[独立审计](ordering/artifact_audit.json)与[测试记录](verification.json)说明核验范围；
重载预测不等于重演优化过程，核心Elo独立重建不等于重建全部旧326字段。
2024–2025最终测试始终封存。

[固定协议](../../docs/research/round13_ordering_protocol.md) ·
[独立结果解释](../../docs/research/round13_ordering_findings.md) ·
[运行前就绪记录](pre_fit_readiness.json)
