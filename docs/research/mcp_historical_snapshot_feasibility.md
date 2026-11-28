# MCP历史快照来源预审

核查日期：2026-11-28。此记录承接[Round12战术资料候选](round12_market_transfer_feasibility.md)，仅回答旧验证年份能否取得当时版本的Match Charting Project（MCP）资料。它不是Round13轮次重放实验的输入，也不是新增模型轮次。未拟合、选参、评分或查看2023逐场错误；未读取2024–2025原始数据、当前HEAD逐分资料或任何完整战术汇总文件。结构化证据见[来源预审JSON](../../results/round13/mcp_snapshot_feasibility.json)。

**结论：本次探查的现行2020、2021、2022三个外层验证起点，以及额外2019起点，都能取得早于各年首个T−21的旧Git快照，技术上可以避免将2022年的charting倒灌旧折；但来源尚未达到模型输入READY。** Git提交时间只提供一种可明确声明的来源时间假设，不能替代独立历史发布存档。逐行身份、汇总方向、编码和重复记录也尚待验证。

## 已核快照

最初指定的来源时点采样为2019/2020/2021，随后按协调者要求补齐2022起点。现已覆盖现行2020/2021/2022三个外层折的起点快照存在性和表头预审；2019作为额外记录保留。这不代表逐训练行时间、身份及汇总语义已全部认证。

验证年起点只从既有`results/round3/development_targets.csv`读取`season`和`tourney_date`，没有读取胜负列。API按`charting-m-matches.csv`路径查询截止日期以前的提交；这证明这些快照存在，**不表示已找出每一种战术文件在截止日前的最后修订**。

| 探查年份 | 首个目标名义日期 | 最早T−21 | 提交声明时间（UTC） | 完整commit | 元数据物理行 / 唯一ID |
|---|---|---|---|---|---:|
| 2019 | 2018-12-31 | 2018-12-10 | 2018-11-26 14:59:59 | [4ae95cee9897b767d6e0b598b0e3345224db3fe0](https://github.com/JeffSackmann/tennis_MatchChartingProject/commit/4ae95cee9897b767d6e0b598b0e3345224db3fe0) | 1,467 / 1,466 |
| 2020 | 2020-01-06 | 2019-12-16 | 2019-12-02 15:10:18 | [3c6edb63dd1f9a3c447bbab185427f9f7f21d2b1](https://github.com/JeffSackmann/tennis_MatchChartingProject/commit/3c6edb63dd1f9a3c447bbab185427f9f7f21d2b1) | 2,322 / 2,318 |
| 2021 | 2021-01-04 | 2020-12-14 | 2020-03-18 18:48:25 | [34bad79b7011e2502a2fa275c441ccc92f04f32b](https://github.com/JeffSackmann/tennis_MatchChartingProject/commit/34bad79b7011e2502a2fa275c441ccc92f04f32b) | 2,577 / 2,573 |
| 2022 | 2022-01-03 | 2021-12-13 | 2021-11-14 23:15:55 | [79fc7a739c77e7d2897ad161626b00baedf3139b](https://github.com/JeffSackmann/tennis_MatchChartingProject/commit/79fc7a739c77e7d2897ad161626b00baedf3139b) | 3,307 / 3,299 |

四个快照的男性元数据文件分别为220,928、354,219、394,491、507,491字节，完整原字节SHA256如下；JSON还保存对应Git blob ID、README/树/API缓存hash及精确URL。

```text
2019 7ef96963c4848b753ae639bb32229b5bcb1e300076c32cb1cb3461a491fca5da
2020 2ab565b753724e335e3320bc3b71e51f869b763a52c93b216dc1eb1202e25d4c
2021 a6465f6c9ec1ecc70b8b5d5d056ffcb6364db37024d8e86b477f8e6857711c6d
2022 d9e40e4ae7900913a1d3faf435fcc6c3bac3648b6b543758f4a0fe0c0920725d
```

2022补充的commit直接从已缓存49条metadata路径ledger中按不晚于2021-12-13 00:00 UTC选取，没有重新搜索或使用后期版本。`commits_2022.json`只是该旧响应的单条提取，不冒称新增API原始响应。提交message写“thru 15 nov 2021”，实际author/committer UTC为11月14日23:15:55；使用后者并保留两者，metadata中最晚比赛为2021-11-09。

原始文件可按`https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/{完整commit}/{文件名}`重取，必须逐文件核验hash，不能将路径替换成`master`或`HEAD`。已核历史README将资料归于Jeff Sackmann / Tennis Abstract MCP的人工charting贡献，许可为CC BY-NC-SA 4.0，并说明定期批量更新。[2018版README](https://github.com/JeffSackmann/tennis_MatchChartingProject/blob/4ae95cee9897b767d6e0b598b0e3345224db3fe0/README.md)不是ATP官方球员身份表；其概括性累计数字也不作为精确覆盖证据。

## 2013起的发布覆盖边界

[项目启动文章](https://www.tennisabstract.com/blog/2013/11/26/the-match-charting-project/)显示2013-11-26，描述已有约50场charting，并允许参与者对录像中的旧比赛补做记录。这支持项目当时已运行，同时说明**比赛日期不等于人工charting首次发表时间**。本次浏览了文章正文，但没有保存原始HTML或独立网页归档，因此不为该网页填写虚构内容hash。

当前可达Git历史中，元数据路径截至2022年返回49个提交：2015/2016/2017/2018/2019/2020/2021/2022分别9/5/2/5/3/4/13/8个。最早返回[2015-03-11提交3da2cd4f39cc4cc7d4c964c3edcf69b5d05254ac](https://github.com/JeffSackmann/tennis_MatchChartingProject/commit/3da2cd4f39cc4cc7d4c964c3edcf69b5d05254ac)，有356个男性唯一ID，比赛日期可早至1980年。其元数据SHA256为`a5402afc8c84756e56a57a999c9b33575bf822d8740a47552831d7676e483657`。

该最早树中男性文件只有metadata和points，尚未见战术汇总文件；README请求404，未将后来README冒充该版本说明。**各汇总文件的首个可用版本仍未知。** 这里的最早日期仅针对当前仓库可达的这个路径，不否定更早网页、已删除路径或其他发布渠道的存在；但没有证据时也不能用它们补齐2013–2014可用性。

四个探查快照的author/committer日期相同且API标记unsigned。Git hash固定内容，不能独立认证首次公开日期；提交时间可以由作者设置。后续若接受Git时间作为保守发布代理，应把该假设和缺少独立存档写入协议，不能宣称严格历史公开时间已证实。

## 表头、身份及解析风险

四个旧快照的metadata表头一致：

```text
match_id,Player 1,Player 2,Pl 1 hand,Pl 2 hand,Gender,Date,Tournament,Round,Time,Court,Surface,Umpire,Best of,Final TB?,Charted by
```

它没有ATP ID，也没有逐条charting发布时间。复合`match_id`含日期、性别、赛事、轮次和姓名；`Player 1/2`不能当作winner/loser直接映射。下一步必须依据源字典和可手算样例核实侧别，再独立建立ATP身份映射，不能利用目标胜负消解姓名冲突。

2019/2020/2021起点快照各含17类男性汇总文件；2022起点快照含16类，旧`ShotDir`文件不在该树中，不能假定所有文件始终存在。本次只读取以下三类及points文件的**首行**，随后关闭响应流，没有下载完整数据体。三类汇总表头跨快照一致：

```text
ServeDirection: match_id,row,deuce_wide,deuce_middle,deuce_t,ad_wide,ad_middle,ad_t,err_net,err_wide,err_deep,err_wide_deep,err_foot,err_unknown
ReturnDepth: match_id,player,row,returnable,shallow,deep,very_deep,unforced,err_net,err_deep,err_wide,err_wide_deep
ShotTypes: match_id,player,row,shots,pt_ending,winners,induced_forced,unforced,serve_return,shots_in_pts_won,shots_in_pts_lost
```

`ServeDirection`只有`row`而没有独立`player`列；`ReturnDepth`和`ShotTypes`同时有两列。因此表头本身不能证明球员侧别、TOTAL与分层行是否重复计数、分母或缺失语义。points表头在2020-03及2021-11快照有删列变化，早期表头还存在重复列名；JSON保存四个版本的完整首行，后续不得假定逐分schema始终不变。

解析异常均保留原字节，没有静默修补：

- 2018快照有一个match ID出现两次：`20091129-M-Tour_Finals-F-Nikolay_Davydenko-Juan_Martin_Del_Potro`。2019和2020快照各有四个重复ID，补充的2021-11快照有八个重复ID，完整列表在JSON。2019提交说明也明确提到移除部分重复；因此资料不是只追加的数据库，后期清洗不能自动回写早期输入。
- 前三个快照均包含`20160304-M-Davis_Cup_World_Group_R1-RR-Frank_Dancevic-Gael_Monfils`的Court未闭合引号，分别位于物理行258、841、955。补充的2021-11快照中，该记录在第1328行已无这个引号异常，但第94行`20210729-M-Olympics-QF-Jeremy_Chardy-Alexander_Zverev`出现另一个Court未闭合引号。这直接说明修订和异常会随版本变化。本预审计数只检查独立物理行的前部ID/姓名及ID日期，不认证异常后的CSV字段。
- 包括最早2015版本在内的五个已读metadata文件均不能严格按UTF-8解码。诊断采用Latin1一对一映射原字节，只为定位和保留证据，不表示已经认定正确字符编码，更不表示已修复姓名乱码。JSON记录首个失败byte offset及原字节。
- 重复ID可能涉及不同chart或修订，尚未查明。不能直接删除、相加或选最后一行，再声称取得可靠特征。

本次不把姓名粗匹配比例当作可部署覆盖率。身份、解析和侧别未核之前，唯一match ID数量只是来源规模。

## 每条训练行自己的T−21

下列是下一阶段来源审计需要验证的规则草案，尚未实现特征或冻结模型菜单：

1. 对每个既有目标，独立计算其原名义赛事日期`T`和`c=T−21天`，保留所有原目标及标签。
2. 选择已接受的发布上界不晚于`c`的完整commit。日期与UTC的边界需事先固定；本次查询保守用cutoff当天00:00 UTC，四个命中均远早于边界。之后同时查metadata和拟用汇总路径的历史，不能假设metadata更新涵盖所有文件变化。
3. metadata和全部战术字段必须来自同一个hash绑定快照，并额外要求历史比赛日期不晚于`c`。只用当时原字节；后来改正、补chart或去重的版本不得进入更早目标。
4. 2009–2022训练行也逐行执行同一规则。不能因为某fold在2020/2021/2022开始，就把fold起点的快照回填该fold所有更早训练样本。
5. 首个可接受快照之前、球员未出现、身份未解决或记录不合格时，保持缺失，并走预先定义的中性/fallback路径；不删除评价目标。保守Git-only方案不能替2009–早2015凭空补来源。
6. 建立每个文件的发布/修订ledger，记录首次出现、修改与删除。2015快照中出现的1980或2013比赛，最多只能证明它在该快照内容中，不能证明它在比赛当年可用。

Round12的[2022-12-04快照433143ec2aabfffa30baf4d81f2ae20759b8f63a](https://github.com/JeffSackmann/tennis_MatchChartingProject/commit/433143ec2aabfffa30baf4d81f2ae20759b8f63a)仍可作为已记录的后期metadata候选；它不解决早期训练可用性。此前文件602,535字节、3,927物理行、3,918唯一ID和SHA均在JSON引用原审计，本次未重新下载。

## 最小下一步与缓存

先仅取一类旧汇总（例如ServeDirection）及相同commit的metadata，核实侧别、TOTAL/分层、分母、重复chart与身份；再查这类文件的早期版本历史。之后才能估算逐训练行的经验证覆盖，并决定是否值得另行设计匹配实验。此文不授权扩大下载范围或开始拟合。

本地临时缓存根目录：`/tmp/atp-round13-mcp-probe`。

| 缓存模式 | 内容 |
|---|---|
| `commits_2019.json`、`commits_2020.json`、`commits_2021.json` | 最初三次按截止时间查询的GitHub API响应 |
| `commits_2022.json`、`2022_retrieval_log.json` | 已缓存ledger的单条提取；新增metadata/README/tree及首行请求的UTC检索日志 |
| `commits_history.json` | metadata路径截至2022年的49条提交记录 |
| `{2019,2020,2021,2022}_matches.txt` / `_readme.txt` / `_tree.txt` | 对应旧快照的原始metadata、README和Git树响应 |
| `{year}_charting-m-*.csv.header.txt` | points或所选汇总文件首行；不是完整CSV |
| `first_matches.txt`、`first_tree.txt` | 已核最早2015快照的metadata与Git树 |

临时缓存可能被系统清理，**不宣称原字节已纳入版本控制**。JSON持久保存精确URL、完整commit/blob ID、字节数、SHA256、全部已读表头和精简提交ledger，足以按固定来源重取并校验。最初请求没有记录精确network retrieval UTC，因此该字段为null；本次2022补充请求记录了实际检索UTC。文件mtime仍仅注明为本地缓存时间，不冒充发布时间或网络检索时间。R13冻结engine、runner、protocol的hash在JSON中仅用于确认本任务未修改它们，不将本预审纳入R13拟合。
