# Round 13：历史淘汰赛轮次重放的依据与限制

**设计审查结论：有条件READY。** 在不改变历史资格、T−21截止、目标集合或学习器配置的前提下，比较整名义日期batch与合法淘汰赛轮次重放，是可证伪的有限实现对照。现有batch有方法依据，不能称为已发现的错误；轮次也不是实际开赛或完成时间。本文只检查方法、代码依赖及无真实标签的合成反例，没有拟合或新增候选，更没有依据2023个别错例选择方案。

这一路线已在[R12决策记录](round12_decisions.md)中独立提出并保留。继续沿用全部2,588场2023、阈值0.5和封存2024–2025；2023仍是反复使用的探索集。

## 一手依据支持什么

| 原始来源及核对位置 | 可以支持的论点 | 不能支持的论点 |
| --- | --- | --- |
| Kovalchik (2016), *Searching for the GOAT of tennis win prediction*, DOI [10.1515/jqas-2015-0059](https://www.degruyterbrill.com/document/doi/10.1515/jqas-2015-0059/html)，§2.2.3、§3.1、§5；[出版者PDF](https://www.degruyterbrill.com/document/doi/10.1515/jqas-2015-0059/pdf?licenseType=free) | 其Elo定义中的t是比赛序号，讨论明确按比赛结束更新；使用当时对手强度有合理动机。 | 论文没有隔离比较本项目的date batch与KO-round重放。它的2014样本、数据窗口、动态K和预测时点不同，不能移植其准确率或称本轮是复现。 |
| [FIDE 2022评级规则](https://handbook.fide.com/chapter/B022022)，§7.1–7.1.1及§8.3.2(b–d) | 官方规则以评级期发布等级分；对各场实际得分减期望得分求和，再乘K，形成赛事/评级期变动。按期汇总是一种合法定义。 | 这是棋类官方评级规则，不能证明本项目的固定K、名义日期batch最优，也不是网球比赛顺序的证据。 |
| Glickman (1999), *Parameter estimation in large dynamic paired comparison experiments*, JRSS C 48:377–394，[作者全文](https://www.glicko.net/research/glicko.pdf)，§3算法(a–c)、§3.2 | 明确先收集一个评级期的比赛，再从期初分布更新；解释短期样本少、长期间能力可能变化的取舍。 | Glicko的概率近似和不确定性更新与固定K Elo不同；其期长建议不是本轮网球K或轮次设置的经验验证。 |
| Glickman, [The Glicko system](https://www.glicko.net/glicko/glicko.pdf)，第2页“The formulas” | 作者方法说明把同一评级期的比赛同时处理，也允许极短评级期接近逐场处理，进一步否定“batch必然错误”。 | 没有证明更细更新必然提高本项目的未来胜率预测。 |

本次检索于2026-11-28使用`nature-academic-search`的多来源检索/引文核对流程；没有挂载academic-search MCP，使用出版者、作者及官方网页。已读取上述论文/方法全文相关段落。FIDE浏览工具直接打开曾超时；随后通过同一官方URL一次普通下载取得完整HTML，临时保存于`/tmp/round13_fide_2022.html`，133,080字节，SHA256为`96857791b2490ffeb3cf7e7cd761dafb40938c93512db0ee3456bc5fbbc47b83`，不是对摘要生成的哈希。另见的2023会议附件带未填批准日期，未将其当作最终生效规则。没有系统检索穷尽性或SOTA声明。

公式核对也有边界：Kovalchik式(4)的HTML及PDF文字抽取显示`期望−胜负`，与其赢者加分语义不一致；本轮不据该抽取文本复制更新符号。保留已有实现的`实际−期望`，该方向也由FIDE §8.3.2明确支持。本轮只借鉴逐场更新的定义，不复制该文整套算法。

## 顺序敏感，不等于顺序信息真实，也不等于必有增益

现有[核心Elo实现](../../scripts/advanced_features.py)使用

```
p(A wins) = 1 / (1 + 10 ** ((R_B - R_A) / 400))
delta_A = K * (y_A - p); delta_B = -delta_A
```

整期batch用期初rating计算该期所有delta，再相加。逐场/逐轮版本把前一更新带入后续期望。由于概率是非线性函数，涉及同一玩家的更新一般不可交换；这是由公式直接推出的数学性质，不需要假称某篇论文已验证本轮效果。互不相交玩家的更新则可交换，因为它们不读写彼此的rating。

**合成反例：** 四名球员初始均1500、K32；半决赛A胜B、C胜D，决赛A胜C。逐轮处理时，决赛双方均1516，故期望仍各0.5。整期batch和逐轮最终都得到`A=1532, B=1484, C=1500, D=1484`；交换半决赛两行顺序仍相同。已用现有`elo_probability`做无数据文件的算术核验。完整平衡签表、等初始rating、相同轮次数的幸存者可以重复这一情形。因此不能把“知道轮次”直接推成“预测一定变化”，更不能推成“更准”。不等初始rating、轮空或不同路径才可能产生非平凡差异，差异方向仍须前向实验回答。

合理KO偏序只要求同一球员先完成早轮再参加晚轮。纯KO同轮内每人至多出现一次时，任意排列不应改变结果；独立签表分支先后也无需伪造真实日期。轮次`R128→R64→R32→R16→QF→SF→F`不能证明哪一天或几点完成比赛，不能据此把某条历史提前准入。

以下是实施前的真实阻断条件，而非增加超参数菜单：

- 同一赛事/轮次出现同一球员多次、同一名义日期跨赛事共享球员、未知轮次或不一致的赛事分组，会使简单轮次排序不能代表合法偏序。须按冻结规则fail closed或保留受影响整日期batch，不能用match_id/tourney_id字典序解决。
- RR或RR+KO混合赛事不能按`RR`标签恢复多场顺序，保留原整期batch。胜者继续参赛的完整性检查应允许资格筛选留下的缺失早轮，不得补写未观察的胜负。
- 只让原来就满足名义日期≤T−21的历史进入重放；保留其原名义日期作窗口、趋势与查询快照边界，不添加“第几轮=第几天”的日期。该做法沿用已有历史可用性假设，不新增完赛时间证据。
- 更新过程按日期和合法轮次构造后，只把整日期结束的状态暴露给原查询接口；同轮排列、输入排列和A/B交换应满足不变/互补测试。

## R5特征的21列依赖链

直接检查[advanced_features.py](../../scripts/advanced_features.py)、[expanded_training.py](../../scripts/expanded_training.py)、[round2_learning.py](../../scripts/round2_learning.py)及[R5冻结registry](../../results/round5/search_registry.json)，得到以下重建范围。它不是按名字猜测所有含`elo`的字段。

| 依赖 | 字段 | 数量 |
| --- | --- | ---: |
| 核心overall/surface rating | 对K16、K32、K64分别重建`elo_kK_diff`、`surface_elo_kK_diff`、`shrunk_surface_elo_kK_diff`、`blend_elo_kK_diff` | 12 |
| 核心K32水平/趋势 | `elo_k32_mean`、`elo_k32_trend90_diff` | 2 |
| 近期实际减期望的汇总 | 窗口90、364、728分别重建`form_W_residual_diff`及`surface_form_W_residual_diff` | 6 |
| 赛制交互 | `format_elo_diff = format_best_of_five * elo_k32_diff` | 1 |
| 合计 | 20列advanced及1列format | **21** |

这里的`surface_form_*_residual_diff`也是按**overall K32**的比赛期望计算后筛同场地历史，并非surface Elo残差。改变核心Elo却沿用旧residual会混合两套定义。趋势既要查询当前cutoff，也要查询cutoff−90日；窗口样本计数、普通胜率、H2H、排名及原赛制flag均应不变。

原`all_inputs_spline_C0.01`固定spec读取其中**20列**；`elo_k32_mean`虽在326列缓存中但不被该spec使用。两个受影响样条是`elo_k32_diff`与`shrunk_surface_elo_k32_diff`。六个受影响设计交互分别为overall Elo×`log_rank_mean`/`surface_is_clay`/`surface_is_grass`，以及shrunk-surface Elo×`surface_is_clay`/`surface_is_grass`/`surface_career_log_count_sum`。按相同训练mask重新fit各自变换和系数，会自然重建这些设计项；不可沿用旧拟合scaler再把更改后的输入冒充同规格重训。

`paper_*elo*`来自[独立WElo状态](../../scripts/paper_margin_features.py)，`ml_*`来自[独立多层级rating bank](../../scripts/multilevel_features.py)，Glicko、点级、图和style也不是上述核心rating的下游。这些字段在本轮保持原样。因此本轮是**核心Elo重放的受控替换**，并非把所有评级系统都改成逐轮算法；它仍保留其他batch评级信息，负结果不能推广为任何历史顺序信息都无用。

## 最小可解释实验与负解释

按已分配范围，只保留两套完整特征：原date batch与KO重放。两者均用原`all_inputs_spline_C0.01`规格，在2020/2021/2022/2023四个外层年份各拟合一次，共**8次全局拟合**；另报告原始K32的成对概率作为无需学习的机制控制。既有K16/32/64是固定输入bank，不构成新的K搜索；不增加混合或新模型菜单。原batch必须先复现既有预测，21列之外逐值保持一致，全部2,588场保留。

若raw K32有变化而同规格模型无改善，可能是原有rank/多层级/点级输入已经吸收有效信息，或重新拟合抵消了rating尺度变化。若两者都无改善，可能是原来batch的平滑更适合有噪声的短期赛果，或顺序差异太小、T−21之后已被后续比赛冲淡。若准确率有小增益但log loss更差，只能报告该取舍，不能称赛前胜率估计更准。若观察到提升，也不能将其归因于真实实赛日期、额外新信息或明确的体能/状态因果机制。

R7的[当前赛事分支](round7_event.md)使用预测赛事已有轮次的额外信息，属于不同信息条件；本轮仅重表达早已合规的历史，不能合并这两种结论。R12固定残差结构的负结果同样不构成所有binary BT方法失败的证据。

在上述边界和工程断言满足时，没有新增方法层面的阻断；它是值得执行的有限反证实验，而不是已获论文背书的70%路径。实际冻结选择、拟合和审计由本轮协议/runner负责，本文不提前报告效果。
