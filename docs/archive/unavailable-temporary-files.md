# 收尾时已不存在的临时文件

2026-11-29只读检查发现下列原始临时文件不在本机。未重跑实验、重取网页或用新输出冒充旧字节；这些文件不在Release结果包中。原引用和校验值保留在对应实验JSON中。

| 原执行日志 | 原记录SHA-256 |
| --- | --- |
| `/tmp/atp-round11-base-tests-final.log` | `5a782af090043ff43da8de4361fefbe7855981b537fd11103c9e679323b6c623` |
| `/tmp/atp-round12-base-tests.log` | `459198756fdff1af9d33867ef37e643b986cf3e3e6f3192410a92f69b96bf695` |
| `/tmp/atp-round12-focused-tests.log` | `3347981c17eeb7b779274ba4ddec1e66dd4e35075546373e1c90135e3e453bbc` |
| `/tmp/atp-round13-base-tests.log` | `7534fc9e38c0ac82efad1d9f926d6f1be983d5b0104b777ad51922103e01b3cd` |
| `/tmp/atp-round13-focused-tests.log` | `adf5fb57f3f839c06a05fce7603c1e39410cbe92237f4fe332750f1e98929250` |
| `/tmp/atp-round14-base-tests.log` | `088cf062f231222c714c72f4222986f475cba8c9811639cca827146852b0ccda` |
| `/tmp/atp-round14-focused-tests.log` | `7d6af88d7b8e7d58fe7cfec5d34d1f5f6aff183aad34ae597e60960a5139acd2` |
| `/tmp/atp-round15-base-tests.log` | `69cad81314b0ce21b8de3eafb62800c11b1b7dd80c0c32cf263ed91a10ed6179` |
| `/tmp/atp-round15-focused-tests.log` | `3e72c7d3b9502055b6c768019380b8bc902ae6dc8b7fb097409b45febd6aa4ed` |
| `/tmp/atp-round15-independent-feature-audit-attempt1.log` | `cb903fde5737abc67a91fdabd8a0738941ca0460b89ccc354774b75b2c218474` |
| `/tmp/atp-round15-independent-feature-audit.log` | `79245ee6281d82d50b09cb11cdb4c6e4b6f5d8c643c17c7f2bc72720b64e309f` |

原引用：[R11验证](../../results/round11/verification.json)、[R12验证](../../results/round12/verification.json)、[R13验证](../../results/round13/verification.json)、[R14验证](../../results/round14/verification.json)、[R15验证](../../results/round15/verification.json)及[R15两次特征审计执行记录](../../results/round15/feature_audit_execution.json)。R14/R15的pre-fit readiness也引用相同测试日志。

另有已不存在的临时来源响应：

- `/tmp/atp-round11-source-probe/2022/` 下12个HTML/PDF/PNG文件。保留[探查清单](../../results/round11/completion/probe_2022_first10.json)及[资格记录](../../results/round11/completion/qualified_pairs.json)。
- `/tmp/atp-round13-mcp-probe/` 下35个已记录哈希的缓存文件。保留[快照可行性清单](../../results/round13/mcp_snapshot_feasibility.json)。
- `/tmp/atp-round13-mcp-audit/charting-m-stats-ServeDirection.csv`。保留[独立来源审查](../../results/round13/mcp_snapshot_review.json)。

这份清单区分现有结果与已丢失的临时来源，不将重新获取内容视为原响应的证明。早期R1–3没有独立保存后期同名的模型审计文件，也不冒称本次补做过该审计。
