# 第十四轮：历史发球方向是否提供额外信息

在完整2,588场2023比赛上，原样条、加入chart曝光、再加入方向组成分别判对
**1706 / 1706 / 1703场**，
准确率 **65.920% / 65.920% / 65.804%**，
log loss为 **0.606453 / 0.607341 / 0.607384**。
本轮没有达到1,812场正确，70%目标未完成。 冻结推荐是 **previous_probability_recommendation**。

这是有条件的来源试验：Git公开时点使用已声明代理，provider计数保留已知噪声，
不是独立归档认证，也不是全量逐分精确重建。旧326列与评价目标全部不变。

## 完整队列对比

| model | information_regime | correct | accuracy | mean_log_loss | additional_correct_for_70 |
| --- | --- | --- | --- | --- | --- |
| rank_reference | 原T−21历史 | 1640 | 0.633694 | 0.629796 | 172 |
| raw_k32_old_date_batch | 原T−21历史输入 | 1640 | 0.633694 | 0.639146 | 172 |
| previous_probability_recommendation | 原T−21历史 | 1696 | 0.655332 | 0.609407 | 116 |
| original | 原T−21历史 | 1706 | 0.659196 | 0.606453 | 106 |
| chart_coverage | 历史 + 条件Git时间MCP | 1706 | 0.659196 | 0.607341 | 106 |
| chart_direction | 历史 + 条件Git时间MCP | 1703 | 0.658037 | 0.607384 | 109 |
| previous_round5_exploration | 原T−21历史 | 1715 | 0.662674 | 0.609871 | 97 |
| market_lambda1 | 历史输入；训练期市场监督 | 1712 | 0.661515 | 0.604599 | 100 |
| history_linear_C0.03_alpha1 | 当前开盘价＋T−21历史修正；缺失回退R4 | 1760 | 0.680062 | 0.596723 | 52 |
| raw_market | 当前末盘价优先；缺失用开盘或R4回退 | 1752 | 0.676971 | 0.587691 | 60 |

![第十四轮对比](round14_comparison.png)

市场行仅为以前的不同信息条件参照，未在本轮重训；最高opening观察行未被选中。
不能用有chart的子集替代完整分母，也不能将新增方向字段的效果称为因果战术优势。

## 预先固定的选择与配对

2020–2021选择 **chart_coverage**，其2022相对R4净增
**+12/2,528**，固定门槛至少+13且loss增加≤.005。
程序为 **retain_round4**；独立记录的pooled选择为
**chart_coverage**。所有选择及OOF哈希在新2023拟合前固定。

| candidate | control | candidate_correct | control_correct | net_correct | loss_change | classifications_changed |
| --- | --- | --- | --- | --- | --- | --- |
| chart_coverage | original | 1706 | 1706 | 0 | 0.000888 | 30 |
| chart_direction | chart_coverage | 1703 | 1706 | -3 | 0.000043 | 23 |
| chart_direction | original | 1703 | 1706 | -3 | 0.000931 | 41 |

全部逐年配对见[matched_controls.csv](models/matched_controls.csv)，前推分数见
[temporal_cv.csv](models/temporal_cv.csv)，日期块探索性区间见[summary.json](models/summary.json)。
区间不校正全部多轮搜索，也不能完全处理跨日期球员依赖。

## 新信息与来源覆盖

51个历史metadata-path快照逐目标按自身T−21选择；一个早期快照当时无该统计文件。
合格来源有 **49,762个快照×比赛**，
不是这么多独立比赛。2023双方有chart **1,289场**，
至少一方 **2,302场**；全部2,588场保留。

先加7个曝光差及3个固定曝光交互，再加deuce/ad各wide和T的比例差及平均熵差。
每条合格历史按728天半衰期加权，每侧三方向用总量30的均匀先验。
没有搜索窗口、先验、阈值或混合。三结构每年同样训练，共12次拟合，设计维数256/266/271。
双方均无记录时新增差分为中性；单边缺失保留missing/exposure差。
重估共享系数仍可能改变双方缺失目标的预测，不声称精确回退旧概率。

原始Total测量的是provider发布的最终记录发球方向计数，包含一些双误方向，
不能称所有发球尝试、成功发球或发球效率。三个固定例子36格吻合；完整旧快照的
stored-field诊断仍有27/2,902组未吻合，未用诊断改写输入或删除更早版本。
方向增量仍可能部分反映首发构成、机会量的非线性或历史对手，而非独立战术机制。
[一手证据及未解决差异](../../docs/research/round14_mcp_evidence.md)保留完整说明。

赛事、身份、日期和surface均核验；实际查到的Olympics→Cincinnati错误连接已在拟合前
用赛事门槛及回归测试阻断。后期快照删除记录时不从旧版本补回；各版本为替换，不能累加。
[独立来源审计](source_artifact_audit.json)重建全部99,524条合格球员行与36,421目标，误差0。
[模型审计](models/artifact_audit.json)与[测试记录](verification.json)说明其余核验范围。

## 复跑与模型交接

先按[原有建模流程](../../docs/modeling.md)恢复原R5前置输入。
[运行环境](environment.json)记录实际Python及依赖版本。若本地没有MCP缓存，
先按已审计manifest恢复102个固定文件并重建合格来源；下载内容必须通过原SHA校验：

```bash
.venv/bin/python -m scripts.restore_mcp_sources_round14
.venv/bin/python -m scripts.mcp_source_round14
.venv/bin/python -m scripts.audit_mcp_source_round14
```

历史API响应另以[原字节副本](source_metadata_history_api.json)随仓库交付；
恢复该项使用副本及原SHA，避免依赖未来API序列化。metadata/aggregate仍绑定固定commit与SHA。

然后使用新空目录重跑模型：

```bash
.venv/bin/python -m scripts.train_mcp_round14 --output /tmp/atp-round14-reproduction --approved-protocol-sha256 d97abdcaba0b32f6eecd7863a09733b322db1f0711f6839d3254ab34bd7ec320
.venv/bin/python -m scripts.audit_mcp_round14 --output /tmp/atp-round14-reproduction
.venv/bin/python -m scripts.report_mcp_round14
```

审计检查新目录；报告命令仍显示仓库原冻结结果。权重及MCP矩阵在本地保存并绑定hash，
逐场OOF/2023概率、固定选择及来源ledger随本轮交付。源数据和模型按固定脚本重建。

仅推断用`--predict-features`与`--predict-mcp-features`，两个CSV必须有相同唯一有序match_id，
前者含原326字段、后者含14个新字段；不会拟合。该新bundle只返回三条实验概率。
若保留R4，正式推荐仍用原R4冻结模型/接口，不将实验列冒充推荐模型。
2024–2025最终测试继续封存，所有这里的2023数值仍是探索性。

[实验协议](../../docs/research/round14_mcp_protocol.md) ·
[决策与反证](../../docs/research/round14_decisions.md) ·
[独立结果解释](../../docs/research/round14_mcp_findings.md) ·
[拟合前就绪](pre_fit_readiness.json)
