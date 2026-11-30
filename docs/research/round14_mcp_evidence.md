# Round14：MCP ServeDirection 来源语义与有限文献证据

本次只审来源，不拟合、不查看 2023 个别预测错误。**结论是允许有明确条件的 published Total 计数试验，不是对全部逐分重建、身份或历史可获得性的认证。** 三个预先固定样例的六名球员、36 个方向格全部复算一致；完整 2018 快照仍有未解释的差异，下面保留原分母、诊断规则和例外。

## 固定来源和读取边界

仅访问 Jeff Sackmann / Tennis Abstract MCP 的提交 `4ae95cee9897b767d6e0b598b0e3345224db3fe0`，不读 HEAD，不读 2024–2025 比赛源。作者 [README](https://github.com/JeffSackmann/tennis_MatchChartingProject/blob/4ae95cee9897b767d6e0b598b0e3345224db3fe0/README.md) 说明逐分 `1st`、`2nd`、`Notes` 为贡献者输入，其余字段由 Excel 生成；stats 表是比赛报告的整数汇总。README 的 Irving 2015 Muller–Smyczek 示例在此提交的 ServeDirection 表中不存在，因此没有用它冒充同版本手算验证。

| 实际读取文件 | SHA-256 |
|---|---|
| [MatchChart 0.2.0.xlsm](https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/4ae95cee9897b767d6e0b598b0e3345224db3fe0/MatchChart%200.2.0.xlsm) | `ae38b4992d0e690ffa73ccedf1d3b1ae99f28a7d4e78148a70b9551238ae3189` |
| [charting-m-points.csv](https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/4ae95cee9897b767d6e0b598b0e3345224db3fe0/charting-m-points.csv) | `080addd8b94298cafe9e7765a8ab47ab8583bb63013f9b1ea8a032c626a105d5` |
| [charting-m-stats-ServeDirection.csv](https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/4ae95cee9897b767d6e0b598b0e3345224db3fe0/charting-m-stats-ServeDirection.csv) | `c936b78816f4b9b6844f885e6090114af265df24f7d7338e7771586d8b4bc512` |
| [charting-m-matches.csv](https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/4ae95cee9897b767d6e0b598b0e3345224db3fe0/charting-m-matches.csv) | `7ef96963c4848b753ae639bb32229b5bcb1e300076c32cb1cb3461a491fca5da` |

60,073,041 字节逐分文件和 476,018 字节工作簿的 Git blob SHA 分别为 `a86440cfb69a40331b8c920cffbfff406948797b`、`a15ba530bf03e67709cc32300f4d9a3156457517`，与原固定 Git tree 一致。工作簿仅解压 XML，未执行宏。完整哈希、URL、计数、差异 ID 和复算例子见 [semantic_audit.json](../../results/round14/semantic_audit.json)。缓存已有文件的 retrieval 字段为空，不能把当前读取时间或文件哈希称为历史发布时间证明。

## 作者说明与实际测量对象

`Instructions` 工作表 A5 指示 Player 1 填先发球者、Player 2 填其对手；A44–A45 定义 `4=wide`、`5=body`、`6=T`、`0=unknown`，并明确两侧发球区使用同一方向字典。A29–A30 说明首发进时整分写在 `1st`，首发失误后第二发及回合写在 `2nd`。A47–A58 定义失误和 let，A201–A205 说明未知整分及罚分编码。三例首分均 `Svr=1`，其逐分计数与 `1 Total`、`2 Total` 各自吻合，支持 row 前缀对应 metadata Player 1/2；**不是胜者/负者顺序**。

三个样例一致支持的解释是：**每服务分最后记录的发球方向**，通常为成功首发，否则第二发尝试。第二发失误、即双误，仍进入六方向计数；前面那次首发失误的方向不另加一次。未知整分或未知方向没有六方向桶。这是 `provider Total final-recorded serve direction counts` 的意图解释，完整快照的例外意味着不能声称已经证明其生成函数对每行精确成立。

方向组成的可用分母是六列之和，或分别对 deuce / ad 的三列求和。它**不等于所有发球尝试数，不等于所有成功发球数，也不总等于服务分数**。模型只能把它当发布的方向组成；不称“落入场内比例”“每次发球的选择概率”“发球效率”或对手弱侧收益。不将错误列加入分母；本审计没有认证 `1 1` / `1 2` 子行的统一含义，尤其其错误列不可直接叫第一/第二发失误率。

## 三个固定样例的手算

前两例固定为 aggregate 文件物理顺序的前两个 distinct ID，追加例固定为全部 ID 排序后首个 2006+ 比赛；未按胜负、统计表现或 2023 错误挑选。文件含后追加的更早比赛，前两例不是全文件日期最早者。下表方向顺序为 deuce **wide/body/T**，随后 ad **wide/body/T**。

| 比赛 / 原 owner | 服务分 | 六方向手算 = provider Total | 分母 | 成功首发 + 第二发尝试 | 其中双误 |
|---|---:|---|---:|---:|---:|
| 1975-12-19 Davis Cup：1 Borg | 71 | 14,13,9 / 15,15,3 | 69 | 32 + 37 | 1 |
| 同场：2 Hrebec | 63 | 5,9,18 / 11,11,9 | 63 | 41 + 22 | 2 |
| 1978-01-25 Pepsi Grand Slam：1 Gottfried | 55 | 6,16,7 / 13,11,2 | 55 | 32 + 23 | 1 |
| 同场：2 Borg | 49 | 10,14,3 / 2,9,11 | 49 | 31 + 18 | 2 |
| 2006-01-07 Doha：1 Federer | 69 | 10,4,22 / 22,5,6 | 69 | 40 + 29 | 0 |
| 同场：2 Monfils | 96 | 19,20,9 / 24,9,15 | 96 | 44 + 52 | 8 |

Borg 1975 的第 97、98 分是 `S`，方向未知，因此 71 服务分仅有 69 个已知最终方向。该场第 107 分，`Pts=30-0`、`Svr=1`、`1st=6n`、`2nd=5d`：一发 T 点下网，二发身体深出界；六方向只给 deuce-body 加 1，不给 deuce-T 加 1。Hrebec 第 93、99 分的第二发 `6n`、`6d` 都给 deuce-T 加 1。Gottfried 1978 第 26 分 `Pts=AD-40`、`1st=6n`、`2nd=5x`，只给 ad-body 加 1。

2006 Monfils 的 96 个方向中有 8 个第二发失误；只保留发进会得到 88，而所有已知方向发球尝试为 148。Federer 对应为 69 / 69 / 98。这直接排除了把同一 Total 六列同时解释为成功发球分布或所有尝试分布的做法。各方向双误数量、原 CSV 行号与所有手算中间数保存在 JSON。

## 全快照复算与未解决差异

读取 246,226 个物理逐分行；114 行是 2009 年终总决赛同场逐分的完全重复，去重后 246,112 行。aggregate 的两个完全重复六行块依旧只保留一份用于比较，得到 **2,902 个独立 match/player Total 组**。普通得分用分数奇偶判断 deuce/ad，数字 tiebreak 和 `TB?=S` 的 super-tiebreak 用数字和奇偶；`S` 共 24 个逐分行。

| 诊断规则（均不替换发布计数） | 精确组 / 2,902 | 未一致组 / 比赛 | 六列绝对差总和 |
|---|---:|---:|---:|
| 原物理逐分：非空 second，否则 first，去前导 let | 2,841 | 61 / 53 | 262 |
| 完全去重 + 上述规则 | 2,843 | 59 / 52 | 148 |
| 完全去重 + strip 空白的非空规则 | 2,848 | 54 / 47 | 143 |
| 完全去重 + 作者保存的 `1stIn` 选择 `Sv1/Sv2` | 2,875 | 27 / 21 | 89 |
| 上一规则 + 没有 second 时回退 first；**未采纳候选诊断** | 2,885 | 17 / 12 | 78 |

发现的差异不只是浮点误差：包括空白 second、非规范首发编码与自动 `1stIn` 冲突、完全重复逐分，以及尚未确定原因的 count / court / owner 对应差异。例如 1981 RG 某点 second 是两个空格；1991 AO 某点首发 `e0` 却存 `1stIn=1`；2013 Wimbledon 某点 `6n3n#` 存 `1stIn=0` 但 second 为空。2013 Tokyo 半决赛两人的已知方向总数相对 raw 重建分别少 5、多 5，不能把这种差异假定为零。最后 17 组也不是已确认仅有 17 组坏数据，诊断重建本身并非作者原始汇总代码。

协调者批准的条件试验使用**当时快照原发布 Total**，不利用这些候选规则改值，不把后见的 2018 差异 ID 名单倒灌成更早快照的删除规则。这一决定保留了有噪声的来源测量对象；不能掩盖分母定义。若后续发现系统性的多数方向或 owner 颠倒，应停止。逐目标自身 T−21 的版本可获得性、身份唯一性、方向交换与结构有效性仍是硬门槛；这些由 [原来源预审](mcp_historical_snapshot_feasibility.md)、[独立来源审查](mcp_snapshot_review.md) 和本轮独立 pipeline 另行验证。本文件没有授予任何尚未过这些门槛的行准入。

## 两篇一手论文：支持机制及反证边界

1. **Tea & Swartz，2022 online / 2023 issue，*The analysis of serve decisions in tennis using Bayesian hierarchical models***，[出版社及 DOI](https://link.springer.com/article/10.1007/s10479-021-04481-7)，[作者全文](https://www.sfu.ca/~tswartz/papers/tennis1.pdf)。§2–4 使用 Roland Garros 2019/2020 跟踪数据，男子部分 82 场、23,588 次发球；分层 multinomial 模型研究方向，发现球员差异以及发球区、手性、第二发等关联。它支持“方向组成含有风格信息”的机制，并提醒混合一二发与过去对手构成会改变组成。其目标是**方向**，不是赛前胜者；还对下网球的意图落点作插补，故不是此处 Total 的同一个测量对象。不能搬用其拟合优度或小样本方向预测表现来声称本项目胜率会提高。

2. **Walker & Wooders，2001，*Minimax Play at Wimbledon***，[出版社及 DOI](https://www.aeaweb.org/articles/pdf/doi/10.1257/aer.91.5.1521)，[作者全文](https://www.johnwooders.com/papers/WimbledonAER.pdf)。§III–V 对有意挑选的十场高水平、较长比赛研究第一发方向，包含首发失误，省略约 6% 的中路发球。方向条件下的得分率总体与 minimax 一致，但选择序列切换过频。其重要反证是：常用某方向不意味着该方向有普遍优势，组成或高 entropy 不能直接当实力；样本选择和忽略中路也限制外推。该文既不否定所有赛前方向特征，也没有测试本项目的 T−21 历史汇总。

因此最有说服力的否证对照仍是相同旧 326 字段、同 cohort、同 learner 上，先加 coverage/opportunity，再加方向组成。即便方向模型改善，也需排除热门球员、较长比赛、首发成功比例及历史对手构成等替代解释。手性几何可以提出有限交互，但不是接发弱侧或因果效果的认证。这里不增加模型菜单，不提出 70% 或 SOTA 主张。

## 搜索范围与复跑

沿用 `nature-academic-search` 的多源搜索/引文核对流程；本环境没有该技能的 academic MCP，实际采用有限 web 发现→出版社元数据→作者全文，非系统综述。查询围绕 serve placement / direction / point outcome、Walker–Wooders、Tea–Swartz；最后实读上述两篇 primary full text 的数据、方法、讨论。TandF `10.1080/02640414.2016.1183805` 全文返回 403，未重试，也没有将其摘要当完整方法依据。此前 Paris chart HTML 403 没有重试或绕过。两篇作者 PDF 的实际字节哈希在 JSON 中；没有查当前 MCP HEAD 或最终测试比赛数据。

```bash
.venv/bin/python -m pytest -q tests/test_mcp_semantics_round14.py
.venv/bin/python scripts/audit_mcp_semantics_round14.py \
  --cache /tmp/atp-round14-semantic \
  --output /tmp/atp-round14-semantic-audit-reproduction.json
```

脚本只下载固定提交的五个允许文件（缓存存在则校验），不训练、不改来源。六个合成测试验证方向/fault、let/未知、普通与 super-tiebreak 得分、不同诊断规则确实分开。审计状态：**来源语义工作 READY；有条件 provider-count 试验可继续其独立准入审查；不是全源认证或模型 READY。**
