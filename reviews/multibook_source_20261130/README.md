# 免费多公司赔率：接口已准备，真实数据待接入

2026-11-30，用户明确要求先找免费来源。结论：优先验证 Tennis API 免费层
的 Pinnacle＋Marathonbet 历史赔率；未找到无需账号且适合直接覆盖当前三年
队列的开放多公司文件。已经实现取同一预测时点报价、逐公司去水、平均胜率、
分歧特征和精确缺失回退；**尚未取得新公司的真实赔率，也没有训练新模型**。
这是接口与可行性进展，不能报成准确率提升。

## 免费来源核查

| 来源 | 文档可确认的条件 | 本次结论 |
| --- | --- | --- |
| [Tennis API](https://docs.tennis-api.com/getting-started) | 免费 50 请求/日；FREE 与 PRO 的普通数据接口一致，需要 RapidAPI 账号和订阅密钥 | 首选覆盖抽查；文档声称历史 Pinnacle/Marathonbet 可追溯至 2010，但最早记录不代表连续完整覆盖 |
| [AcesAPI](https://acesapi.com/data/tennis-odds-history) | 每月 500 免费 credits，无需银行卡；多公司历史报价，但 2021–2023 仅覆盖四大满贯 | 次选小样本抽查；不能把大满贯子集的准确率直接与原全量 2,588 场相比 |
| [Betfair 历史数据](https://historicdata.betfair.com/) | Basic 免费，需注册并先把数据加入账号；[下载 API](https://support.developer.betfair.com/hc/en-us/articles/12859956891932-How-Can-I-Make-HTTP-Requests-to-the-Historical-Data-API)需要会话身份 | 交易所记录需单独核对报价定义、时间和历史覆盖，暂不与固定赔率直接混合 |
| [TennisExplorer](https://www.tennisexplorer.com/terms-of-use/) | 普通 HTTP 可读历史列表，但 2.10–2.11 对提取数据库和自动抓取设有限制 | 只检查一个 2023 日历页及使用条款，未批量抓取或引入模型 |
| [vigarchive](https://vigarchive.com/datasets/tennis-results-and-odds/) | 完整数据收费；公开样例是 2025 WTA，非本项目训练数据 | 不购买，也不以样例代替所需三年数据 |

原 tennis-data 来源及其镜像没有重试。没有注册任何账号、订阅付费服务、
发送联系邮件、使用他人密钥或打开本项目 2024–2025 ATP 最终测试。
网页检索确实展示了 vigarchive 的 2025 WTA 样例；它不是封存的 ATP 队列，
未进入数据集或分析。所有覆盖/额度陈述均为当日供应方文档说明，尚未通过
认证 API 实测。免费额度若变化，以订阅界面实际内容为准。

## 怎么加，为什么先保持简单

1. 先固定每场的一个赛前决策时点，并对每家公司取不晚于该时点的最新
   有效双边报价；最大报价年龄默认 48 小时。精确时点与来源时间可靠性
   必须在训练前确定，不能看结果再选。
2. 每家公司独立计算 `p(A)=(1/odds_A)/(1/odds_A+1/odds_B)`，然后等权平均。
   不直接平均原始赔率，也不把不同公司的最大价拼成一家公司的概率。
3. 与同一时点的 Pinnacle 单公司预测比较，再做同输入历史修正比较。
   增量先限制为三个特征：共识相对 Pinnacle 的偏移、分歧×市场实力差、
   分歧×历史实力差。分歧本身不能不分 A/B 地给任意一方加分。
4. 加权融合、按场地分权或大模型均暂缓。更多公司可能只是重复同一信息，
   多加参数也可能过拟合。只有真实的前推结果才能决定哪种方法更好。

保留全部目标；新增公司缺失时沿用单公司，主公司也缺失时精确回退同一个
已声明的历史基准。另报覆盖子集上的配对比较。旧 Pinnacle 开盘数据没有逐笔
时间戳，**不能假装它与新增公司的某个快照同时**；同步比较需两家都从同一
可核验历史源取价，旧 68.01% 仅为另外一个已声明信息条件下的参照。

## 已准备的可执行内容

- [特征实现](../../scripts/multibook_features.py)：最新有效同截止报价、A/B 身份
  核验、去水共识、分歧、低维修正输入、精确回退。仅接受 2021–2023 目标。
- [采集探针](../../scripts/probe_multibook_source.py)：18 次请求，按 3 年×3 场地
  每格选两场；按 match ID 哈希选取，不读取胜负标签。只测可用性，不评分。
- [真实目标请求清单](probe_plan.json)：无需密钥即可生成；没有发送请求。
- [测试](../../tests/test_multibook_features.py)：时间泄漏、赔率方向、去水计算、
  缺失回退、重复报价、结果字段污染、封存年份和无密钥停止。

探针按球员名字和报价年份查询，同一对球员可能有多场比赛。供应方明确指出
调换查询球员顺序不会调换赔率顺序，因此**探针输出不是可直接训练的表**。
下一步必须核对来源球员 ID、场次、场地和轮次，显式映射到项目 A/B；不得借助
胜者/比分选择映射。旧赛果排序和聚合最低/最高价也不能直接变成赛前输入。

## 取得免费访问后的命令

在 [RapidAPI 的 Tennis API 页面](https://rapidapi.com/jjrm365-kIFr3Nx_odV/api/tennis-api-atp-wta-itf)
选择免费档，保持密钥只在本机。以下在项目目录的 zsh 终端执行，隐藏输入，
密钥不会写进命令历史、脚本或 Git：

```zsh
read -rs 'TENNIS_RAPIDAPI_KEY?粘贴免费 API 密钥（输入隐藏）：'
export TENNIS_RAPIDAPI_KEY
.venv/bin/python -m scripts.probe_multibook_source fetch \
  --plan reviews/multibook_source_20261130/probe_plan.json \
  --output data/raw/multibook_probe_20261130
unset TENNIS_RAPIDAPI_KEY
```

最多 18 次请求，无自动重试、无升级订阅；401/403/429 会立即停止。输出目录
必须不存在以保留已有记录。请勿将密钥发到聊天里。完整三年逐场历史采集
可能远超一天免费额度；先用这 18 次验证是否值得继续，并考虑按球员对/年份
去重查询以及缓存。当前缺少密钥，因此没有实测来源覆盖或模型成绩。

复跑本地验证：
`.venv/bin/python -m pytest tests/test_multibook_features.py -q`

研究记录沿用 [前次可行性讨论](../../docs/research/multibook_feasibility_20261130.md)，
本次新增事实修正了“只能付费取得历史赔率”的可能误解：存在需账号的免费
有限额度。来源许可/时间语义、真实匹配覆盖通过后再冻结训练方案；没有模拟
独立审稿人，也没有将来源广告当作预测改善证据。
