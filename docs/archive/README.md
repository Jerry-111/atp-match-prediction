# 第1–15轮完整实验归档

用户于 **2026-11-29** 决定停止优化并交付全部实验结果。归档保存当时所有现有实验产物；70%目标未达成，2024–2025最终测试仍封存。这里不启动训练或重新选择模型。

- [全部实验索引：每轮报告、notebook、预测、协议和审计](../experiments-index.md)
- [GitHub Release：完整模型与结果下载](https://github.com/Will7480/atp-match-prediction/releases/tag/experiments-r1-r15-2026-11-29)
- [逐文件清单](files.csv)：仓库相对路径、字节数、SHA-256、轮次、原来是否跟踪
- [归档清单](manifest.json)：原实验提交、每轮文件数和各下载分片的大小/校验值
- [分片校验值](SHA256SUMS) · [本地完整性验证](local_verification.json) · [GitHub上传核验](remote_verification.json) · [实际下载恢复核验](remote_round15_verification.json)
- [第三方模型来源及原许可](third_party/README.md)

## 包含什么

归档包含 `results/` 下全部 **556个非缓存文件**：原来已跟踪的441个文件，加上此前被忽略的115个文件。包括已保存模型、开发特征、OOF及2023逐场预测、冻结选择、对比表、来源资格表、审计、图表，以及实际留下的失败运行记录。所有第1–15轮都保留；第一轮目录名为 `results/modeling/`。

模型权重包括2.64 GB的R7 foundation推断bundle，另保留原checkpoint和来源manifest。报告、notebook、HTML、实验代码、协议及这些下载清单也保存在Git分支 `codex/strong-model-validation`，通过[PR #5](https://github.com/Jerry-111/atp-match-prediction/pull/5)交付。Release位于该分支所属的 `Will7480` fork，尚未声称合并到上游main。

每轮使用一个gzip tar流，按不超过1 GiB切成有序分片。单片轮次也使用 `.part001` 后缀；R7有多片，必须按清单顺序连接。GitHub对普通Git大文件和Release资产采用不同限制，因此大模型作为Release资产发布，而不是强行放入Git对象历史。[GitHub官方说明](https://docs.github.com/en/repositories/creating-and-managing-repositories/repository-limits) · [Release资产说明](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)

## 下载、验证与恢复

在本仓库根目录执行，需已安装GitHub CLI及Python 3.12。下载不会训练模型：

```sh
gh release download experiments-r1-r15-2026-11-29 \
  --repo Will7480/atp-match-prediction \
  --dir /tmp/atp-results-download \
  --pattern 'round*-results.tar.gz.part*' \
  --pattern manifest.json --pattern files.csv --pattern SHA256SUMS
cmp docs/archive/manifest.json /tmp/atp-results-download/manifest.json
cmp docs/archive/files.csv /tmp/atp-results-download/files.csv
python3 scripts/verify_experiment_archive.py --directory /tmp/atp-results-download
```

验证器逐片检查大小和SHA-256，再流式读取压缩包，对每个文件核验路径、类型、大小和SHA-256，检查遗漏及重复。它不反序列化模型，不运行推断或优化。

通过后可恢复到当前工作区原来的 `results/` 路径：

```sh
python3 scripts/verify_experiment_archive.py \
  --directory /tmp/atp-results-download --restore "$PWD"
```

已有且一致的文件保留；已有文件不一致时拒绝覆盖。只需某一轮时，下载该轮全部分片和三个清单文件，例如第15轮：

```sh
gh release download experiments-r1-r15-2026-11-29 \
  --repo Will7480/atp-match-prediction \
  --dir /tmp/atp-round15-download \
  --pattern 'round15-results.tar.gz.part*' \
  --pattern manifest.json --pattern files.csv --pattern SHA256SUMS
cmp docs/archive/manifest.json /tmp/atp-round15-download/manifest.json
cmp docs/archive/files.csv /tmp/atp-round15-download/files.csv
python3 scripts/verify_experiment_archive.py \
  --directory /tmp/atp-round15-download --round 15 --restore "$PWD"
```

恢复后使用各轮原环境与[建模/推断说明](../modeling.md)。R7基础模型及R9神经网络等分支有自己的依赖要求；归档不包含虚拟环境。若某个后续模型还依赖前轮文件，应恢复对应轮次或下载全部。

## 明确的范围与缺口

只排除 `results/` 中一个Python字节码缓存。原始年度供应商文件、虚拟环境、系统缓存和第三方网页下载缓存不属于本次结果包；年度源数据继续按仓库manifest从原站取得，未打包封存年度原始赛果。

**11个原来放在 `/tmp` 的执行日志已经不存在，不能恢复或补造。** 相关测试计数、原哈希、审计和文字说明仍在Git及本归档。部分R11/R13临时HTML/PDF/PNG/CSV来源响应也已不存在；保留的URL、清单和审查结论不等于原始响应字节仍在。详见[不可恢复的临时文件记录](unavailable-temporary-files.md)。已保存在 `results/` 的R7失败日志、R11执行顺序修正、R12数值试验及所有后续负结果均包含。

本次归档的字节校验不意味着重新训练了15轮，不会扩大各轮原审计范围，也不把探索结果改称独立最终测试。归档脚本是收尾工具，没有修改被冻结的训练源文件、模型或分数。
