# 第十五轮：历史盘序是否增加预测信息

在同一完整2,588场2023比赛上，**原模型 / 无序组成控制 / 真实盘序 / 固定伪盘序**分别判对
**1706 / 1702 / 1695 / 1697场**，准确率 **65.920% / 65.765% / 65.495% / 65.572%**，log loss为 **0.606453 / 0.606375 / 0.606768 / 0.606510**。
本轮四条实验概率最多判对1,706场，距1,812场还差106场，70%目标未完成。 冻结推荐是 **previous_probability_recommendation**。2022升级门槛未通过，继续保留R4历史推荐。

真实盘序相对无序控制的正确数变化为 **-7场**、
log loss变化为 **+0.000393**；
相对同容量伪盘序分别为 **-2场**、
**+0.000258**。这里loss变化为候选减控制，负值较好。
这些是重复使用2023后的探索比较，不是SOTA或独立泛化证据。

## 完整队列及不同信息条件

| model | information_regime | correct | accuracy | mean_log_loss | brier | additional_correct_for_70 |
| --- | --- | --- | --- | --- | --- | --- |
| rank_reference | 原T−21历史输入 | 1640 | 0.633694 | 0.629796 | 0.220156 | 172 |
| raw_k32_old_date_batch | 原T−21历史输入 | 1640 | 0.633694 | 0.639146 | 0.223312 | 172 |
| previous_probability_recommendation | 原T−21历史输入 | 1696 | 0.655332 | 0.609407 | 0.211493 | 116 |
| original | 原T−21历史输入 | 1706 | 0.659196 | 0.606453 | 0.210323 | 106 |
| unordered | 原T−21历史输入 | 1702 | 0.657651 | 0.606375 | 0.210332 | 110 |
| real_order | 原T−21历史输入 | 1695 | 0.654946 | 0.606768 | 0.210501 | 117 |
| pseudo_order | 原T−21历史输入 | 1697 | 0.655719 | 0.606510 | 0.210379 | 115 |
| previous_round5_exploration | 原T−21历史输入 | 1715 | 0.662674 | 0.609871 | 0.211658 | 97 |
| market_lambda1 | 历史输入；训练期市场监督 | 1712 | 0.661515 | 0.604599 | 0.209549 | 100 |
| history_linear_C0.03_alpha1 | 当前开盘价＋T−21历史修正；缺失回退R4 | 1760 | 0.680062 | 0.596723 | 0.206387 | 52 |
| raw_market | 当前末盘价优先；缺失用开盘或R4回退 | 1752 | 0.676971 | 0.587691 | 0.202766 | 60 |

![第十五轮对比](round15_comparison.png)

前八行使用原T−21历史条件；历史市场监督行与当前opening/latest报价行另列。
四条市场或raw Elo参照直接保留上一轮已审核结果，未在本轮重训。
最高opening观察行仍是**未选中**的历史探索结果，不因它在此表领先而替换推荐。
原R5准确率探索也只是参照。每行分母均为2,588，阈值固定.5，不按历史覆盖筛目标。

## 冻结选择与前推比较

2020–2021先选择 **real_order**，在2022相对R4净增
**+1/2,528**（候选1698场、R4 1697场）。
2022 log loss为 **0.590171 / 0.594658**；
升级必须净增至少13场，且loss增加不超过.005。
程序结果是 **retain_round4**；pooled 2020–2022选择是
**original**，只有通过上述门槛才采用它。
伪盘序不参与early、pooled或推荐选择。新2023拟合前已保存并哈希绑定OOF与决策。

| year | model | rows | correct | accuracy | mean_log_loss |
| --- | --- | --- | --- | --- | --- |
| 2020 | original | 1214 | 804 | 0.662273 | 0.607519 |
| 2020 | unordered | 1214 | 808 | 0.665568 | 0.607172 |
| 2020 | real_order | 1214 | 804 | 0.662273 | 0.608073 |
| 2020 | pseudo_order | 1214 | 806 | 0.663921 | 0.607259 |
| 2020 | previous_probability_recommendation | 1214 | 796 | 0.655684 | 0.606605 |
| 2021 | original | 2388 | 1569 | 0.657035 | 0.604427 |
| 2021 | unordered | 2388 | 1565 | 0.655360 | 0.604108 |
| 2021 | real_order | 2388 | 1577 | 0.660385 | 0.604167 |
| 2021 | pseudo_order | 2388 | 1563 | 0.654523 | 0.604173 |
| 2021 | previous_probability_recommendation | 2388 | 1566 | 0.655779 | 0.610484 |
| 2022 | original | 2528 | 1708 | 0.675633 | 0.590154 |
| 2022 | unordered | 2528 | 1704 | 0.674051 | 0.590120 |
| 2022 | real_order | 2528 | 1698 | 0.671677 | 0.590171 |
| 2022 | pseudo_order | 2528 | 1699 | 0.672073 | 0.590460 |
| 2022 | previous_probability_recommendation | 2528 | 1697 | 0.671282 | 0.594658 |

本轮四结构 × 四年份 = **16次全局拟合**，没有新增混合、窗口、种子或阈值搜索。
原326字段逐值保全，共享学习器、训练行、三年权重、变换和正则设置保持一致。
全部22个新字段可构建，但真实和伪模型各只使用18共同字段加各自两项残差。

| structure | added_fields | design_width | selection_role |
| --- | --- | --- | --- |
| original | 0 | 256 | eligible |
| unordered | 18 | 274 | eligible |
| real_order | 20 | 276 | eligible |
| pseudo_order | 20 | 276 | report only |

## 配对增量与解释边界

| candidate | control | candidate_correct | control_correct | net_correct | loss_change | classifications_changed |
| --- | --- | --- | --- | --- | --- | --- |
| unordered | original | 1702 | 1706 | -4 | -0.000079 | 42 |
| real_order | unordered | 1695 | 1702 | -7 | 0.000393 | 33 |
| pseudo_order | unordered | 1697 | 1702 | -5 | 0.000135 | 17 |
| real_order | pseudo_order | 1695 | 1697 | -2 | 0.000258 | 28 |
| real_order | original | 1695 | 1706 | -11 | 0.000315 | 61 |

| comparison | accuracy_gain_pp | accuracy_95pct_pp | log_loss_reduction | loss_reduction_95pct |
| --- | --- | --- | --- | --- |
| unordered_vs_original | -0.154560 | [-0.641, +0.299] | 0.000079 | [-0.000878, +0.001012] |
| real_order_vs_unordered | -0.270479 | [-0.612, +0.089] | -0.000393 | [-0.001290, +0.000485] |
| pseudo_order_vs_unordered | -0.193199 | [-0.472, +0.083] | -0.000135 | [-0.000348, +0.000095] |
| real_order_vs_pseudo_order | -0.077280 | [-0.493, +0.344] | -0.000258 | [-0.001062, +0.000546] |
| real_order_vs_original | -0.425039 | [-1.056, +0.161] | -0.000315 | [-0.001379, +0.000745] |

区间中的accuracy gain和log loss reduction均为正值较好；上表loss_change则是负值较好。
这些2,000次日期块bootstrap区间没有校正多轮试验，也不能完全处理跨日期球员依赖。
逐年全部五种对照见[matched_controls.csv](models/matched_controls.csv)。

问题限于**历史盘胜负路径，包括首盘失利后的恢复路径**。共同控制包含十个赛制×长度×本人
整场胜负细胞、parsed/unparsed次数、盘/场胜率、无序转移期望及机会数。
真实与伪序列保留同一盘胜负multiset、终盘、赛制/长度和转移机会数；每场先求实际转移
减全部prefix排列的精确期望，再历史加权、收缩。

这不是心理韧性或因果momentum的识别。BO3直落两盘残差为0；三盘时每位球员有一个
转移残差恒为0，信息主要反映首盘与决胜盘路径。残差满足
`R_WW + R_LW = prefix_win_count / prefix_length − first_set_win`，不是两种独立能力。
完整每盘games tuple被保留，但模型**未完全控制game margins或逐分质量**，历史对手差异仍可能解释结果。
伪序列是source ID、固定salt158与位置的单次hash排列，保留终盘并允许identity；它是计算负对照，
不是随机实验或置换显著性检验。详见[一手证据与反例](../../docs/research/round15_set_order_evidence.md)。

## 来源、覆盖与时间边界

在最大允许cutoff 2023-10-16之前，合格旧Tour历史有
**43,998场**，其中可解析 **43,996场**，
不支持的比分 **2场**。未解析历史保留缺失计数，不删除目标。
可变prefix历史 **16,930场**，固定伪排列实际改变
**9,461场的盘W/L序列**；并非仅hash位置或games tuple变化，
也不是所有来源均产生新的顺序信息。

| source_format_length | matches |
| --- | --- |
| BO3_3sets | 12614 |
| BO3_2sets | 22749 |
| BO5_3sets | 4317 |
| BO5_4sets | 2677 |
| BO5_5sets | 1639 |
| unparsed | 2 |

2023双方有可解析历史 **2,492场**、至少一方
**2,586场**；双方有可变prefix历史 **2,423场**，
双方有BO5五盘历史 **1,909场**。覆盖都按每个目标自己的窗口计算。
每条训练/预测行都用自身名义赛事日T−21，窗口为[cutoff−1460天, cutoff]，固定728天半衰期。
每类转移总先验20；没有当前目标比分或未来比分输入。采用原名义日期惯例，不声称拥有真实逐场完成时间。
双方均无合格历史时新增差分为0；仅一方缺失时仍保留与另一方的差异。
重估共享系数仍可改变预测，不能承诺精确回退原概率。

[来源资格记录](source_qualification.json)、[原始文件manifest](source_manifest.json)、
[独立来源与特征审计](feature_artifact_audit.json)及[独立模型审计](models/artifact_audit.json)
提供可核验边界。模型审计检查全部保存的16模型、变换与预测；未重跑优化，也未从原始数据独立重建全部旧326字段。

## 复跑与交接

先按[原建模流程](../../docs/modeling.md)准备已绑定的旧R5矩阵与历史缓存。
[运行环境](environment.json)与[验证记录](verification.json)保存实际依赖和检查范围。
下列来源步骤使用固定2006–2023年度文件，依次重建来源、特征smoke及其独立审计；不打开2024–2025 raw：

```bash
.venv/bin/python -m scripts.set_order_source_round15
.venv/bin/python -m scripts.set_order_features_round15
.venv/bin/python -m scripts.audit_set_order_features_round15
```

模型复跑须使用一个**新的空目录**，并通过原readiness全部文件hash校验：

```bash
.venv/bin/python -m scripts.train_set_order_round15 --output /tmp/atp-round15-reproduction --approved-protocol-sha256 0638cf97df98ba05c84f843f9ae399fc52a33d3f7783de4b539345a43ccb0a63
.venv/bin/python -m scripts.audit_set_order_models_round15 --output /tmp/atp-round15-reproduction
.venv/bin/python -m scripts.report_set_order_round15
```

最后的报告命令默认仍显示仓库原冻结目录`results/round15/models`，不会替换为临时复跑结果。
如只需推断，两个CSV必须含相同唯一且同顺序的match_id：第一个含原326字段，第二个含22个新字段。

```bash
.venv/bin/python -m scripts.train_set_order_round15 --output results/round15/models --predict-features /path/to/original_features.csv --predict-order-features /path/to/set_order_features.csv
```

输出为所选bundle目录的`inference_predictions.csv`。该bundle只返回original/unordered/real_order/pseudo_order
四条实验概率，不包含R4估计器；若冻结推荐保留R4，沿用其原冻结模型及推断接口。
2024–2025最终测试继续封存；本轮与所有以前2023结果仍是探索性的，不能据此宣称SOTA。

[固定协议](../../docs/research/round15_set_order_protocol.md) ·
[决策记录](../../docs/research/round15_decisions.md) ·
[独立结果解释](../../docs/research/round15_set_order_findings.md) ·
[拟合前就绪](pre_fit_readiness.json) ·
[2023前冻结](models/pre2023_freeze.json) ·
[前推分数](models/temporal_cv.csv) ·
[冻结选择](models/frozen_selection.json)
