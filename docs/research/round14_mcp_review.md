# Round14：文献核验后的独立缩限与代码审阅

阶段：初始独立构想及共同 pool 之后、有限一手文献核验之后、任何本轮模型拟合之前。已有十三轮结果与 MCP 路线是共同锚点，这不是盲法。按 `scientific-brainstorming` 的 literature-aware reopening 再独立判断，不增加搜索或候选菜单。

**决定建议：保留 old / coverage / direction 三个固定结构，但把解释缩限为“发布的 Total 方向组成相对于 matched exposure 的增量预测信息”。** 没有找到足以推翻这个有条件小试验的证据，也没有找到可预测其准确率收益、70% 或 SOTA 的直接证据。准入和算法冻结仍由协调者及独立审计决定。

| 记录类别 | 支持或挑战 | 对本轮的约束 |
|---|---|---|
| Located evidence | [Tea–Swartz 作者全文](https://www.sfu.ca/~tswartz/papers/tennis1.pdf)研究球员、发球区、手性和场景与发球方向的关联。 | 支持方向组成可能有稳定信息；该论文预测方向，不能转述为赛前胜者预测收益。其意图方向插补与 MCP Total 并非同一测量。 |
| Located evidence / challenge | [Walker–Wooders 作者全文](https://www.johnwooders.com/papers/WimbledonAER.pdf)的方向条件得分率与混合均衡相容，选择序列又不完全独立。 | 常用某方向不等于强；边际 entropy 不是序列随机性、因果发球效率或对手弱侧。 |
| Measurement assumption | 本轮 Total 混合成功首发和第二发尝试，包含有方向的双误，并有未重现的发布计数。 | 测量对象保持 provider counters；不得改叫 all-attempt 或 serve-in distribution。未知方向不是中路。 |
| Rival explanation | chart popularity、历史对手构成、首发进入二发的比例，以及来源修订可能产生表观关联。 | coverage 是必要但不充分的机制控制。旧 style 中 first-in 等信息不能保证完全排除这些解释。 |
| Disconfirming prediction | direction 相对 coverage 在 forward folds 没有增量，或概率损失恶化、收益仅为 coverage。 | 否定本轮既定表示的实用增量；不能据此否定全部战术信息，也不追加窗口、先验、交互或 learner 网格。 |

固定的 728 天衰减、每侧 30 次均匀先验是务实选择，论文没有为它们给出最优性依据。保留这点，而不是为了加强理论叙事回填“论文推荐参数”。当前协议已不包含手性交互，本审阅不把它补回来。

独立读取 [协议](round14_mcp_protocol.md)、[特征源码](../../scripts/mcp_features_round14.py) 和 [对应测试](../../tests/test_mcp_features_round14.py) 后，未发现改变三结构结论的计算阻断。已核对：每个 query 的 T−21 版本选择、旧快照不被新修订回填、衰减与先验手算、A/B 奇偶、顺序及分批、未知 profile 中性、原始标签拒绝和最终年份拒绝。15 个已有特征测试通过。来源独立身份/时间审计和 runner 生命周期测试是另两道检查，不由这 15 个测试代替。

一个交付解释限制：双方无可用 profile 时，新增特征为零或均匀先验差为零；但 coverage/direction 会重新估计共享系数，因此其概率通常**不等于**旧模型的概率。报告应称“零新增特征/prior-only”，不能称“所有未覆盖比赛精确回退旧预测”。全 cohort 的影响可能通过共享系数变化传播到未覆盖行。

本记录不修改已核验的 [语义证据](round14_mcp_evidence.md) 或其 [JSON](../../results/round14/semantic_audit.json)。后续 runner 审查将独立验证完整 6,130 OOF / 2,588 cohort、固定选择集合、2023 前冻结、旧 326 字段保留、来源审计失败拒绝拟合和无拟合/无标签推理；本记录本身不表示 runner CODE READY。

## 实现审阅完成记录

上段是初次审阅时的状态。随后已独立完成 [训练 runner](../../scripts/train_mcp_round14.py) 及 [合成/mock 生命周期测试](../../tests/test_train_mcp_round14.py)；未调用真实 optimizer、未打开真实目标数据。

检查覆盖：固定 4 个 selector 项（三结构与 R4）；完整 1,214 / 2,388 / 2,528 OOF 折；2022 的 12/13 正确场数边界及独立损失护栏；2022 不能改变 early choice；256/266/271 设计宽度；源审计、三角色确认、必要哈希和最终年份封存任一失败即拒绝；原 326 列在每次模拟训练调用中逐值相同；9 个开发 mock fit 完成后先写选择与 OOF 冻结，再开始 3 个最终 mock fit；旧控制不复现则在额外结构之前停止；冻结选择/来源/确认记录被修改则不生成完成 manifest；保存与重载的全 2,588 行一致；推理跳过 source/readiness/fit/训练标签，额外 poison 标签列不会传给预测器。

审阅期间提出的空哈希字典和新特征索引/schema 缺少提前检查已由协调者修复；测试包含回归案例。特征侧还加固了相同时间 snapshot 歧义拒绝、availability 必须等于 author/committer 最大值及跨年日期合法范围。本次联合运行 **15 个 runner tests + 16 个 feature tests = 31 passed，36 个 subtests passed**。这是代码与合成验证 READY；真实来源审计、协调者最终冻结和经验拟合仍须分别记录，不把模拟通过称为真实结果。
