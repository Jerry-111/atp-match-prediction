"""Render the audited conditional MCP information experiment."""
from __future__ import annotations

import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter
import numpy as np
import pandas as pd

from scripts.train_models import ROOT, sha256
from scripts.report_round7 import verify_scores, rebase_links
from scripts.report_round11 import table

OUT = ROOT / 'results/round14'
DATA = OUT / 'models'
LABELS = {
    'rank_reference': 'Rank baseline',
    'raw_k32_old_date_batch': 'Raw overall Elo K32',
    'previous_probability_recommendation': 'R4 historical reference',
    'original': 'Matched original spline',
    'chart_coverage': 'Spline + chart exposure',
    'chart_direction': 'Spline + exposure + directions',
    'previous_round5_exploration': 'R5 frozen accuracy exploration',
    'market_lambda1': 'Train-market supervision (prior)',
    'history_linear_C0.03_alpha1': 'Current opening + history (unselected)',
    'raw_market': 'Current latest quote (prior)',
}


def read(path):
    return json.loads(path.read_text())


def main():
    targets = pd.read_csv(ROOT / 'results/round3/development_targets.csv')
    targets = targets.loc[targets.season.eq(2023)]
    scores = pd.read_csv(DATA / 'validation_comparison.csv')
    predictions = pd.read_csv(DATA / 'validation_predictions.csv')
    verify_scores(scores, predictions, targets)
    audit = read(DATA / 'artifact_audit.json')
    if audit['status'] != 'passed':
        raise ValueError('Independent model audit must pass before reporting')
    registry, frozen, summary = (read(DATA / name) for name in
                                ('search_registry.json', 'frozen_selection.json', 'summary.json'))
    if summary['final_test_evaluated'] or sha256(DATA / 'frozen_selection.json') != summary['frozen_selection_sha256']:
        raise ValueError('Frozen decision or final-year seal changed')
    qualification = read(OUT / 'source_qualification.json')
    source_audit = read(OUT / 'source_artifact_audit.json')
    if source_audit['status'] != 'passed_source_mechanics_only':
        raise ValueError('Independent source mechanics audit must pass')
    prior = pd.read_csv(ROOT / 'results/round13/overview_comparison.csv')
    rows = []
    for row in scores.to_dict('records'):
        regime = '历史 + 条件Git时间MCP' if row['model'].startswith('chart_') else '原T−21历史'
        row.update(branch='mcp', information_regime=regime)
        rows.append(row)
    for row in prior.loc[prior.model.isin(['raw_k32_old_date_batch', 'market_lambda1',
                                          'history_linear_C0.03_alpha1', 'raw_market'])].to_dict('records'):
        rows.append({key: row[key] for key in ('model', 'matches', 'correct', 'accuracy',
                                             'mean_log_loss', 'brier', 'branch', 'information_regime')})
    display = pd.DataFrame(rows).set_index('model').loc[list(LABELS)].reset_index()
    if not display.matches.eq(2588).all():
        raise ValueError('Complete common cohort required')
    display['additional_correct_for_70'] = 1812 - display.correct
    display.to_csv(OUT / 'overview_comparison.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharey=True)
    yy = np.arange(len(display))
    colors = ['#327d72' if n == 'chart_direction' else '#bd873e' if n == 'chart_coverage'
              else '#738399' for n in display.model]
    axes[0].scatter(100 * display.accuracy, yy, c=colors, s=65)
    axes[1].scatter(display.mean_log_loss, yy, c=colors, s=65)
    for i, row in display.iterrows():
        axes[0].text(100 * row.accuracy + .12, i, f'{row.accuracy:.2%} ({int(row.correct)})', va='center', fontsize=9)
        axes[1].text(row.mean_log_loss + .0008, i, f'{row.mean_log_loss:.5f}', va='center', fontsize=9)
    axes[0].set_yticks(yy, [LABELS[n] for n in display.model])
    axes[0].invert_yaxis()
    axes[0].axvline(70, color='#a94141', linestyle='--')
    axes[0].set_xlim(min(62, 100 * display.accuracy.min() - 1), max(71.5, 100 * display.accuracy.max() + 2))
    axes[1].set_xlim(display.mean_log_loss.min() - .004, display.mean_log_loss.max() + .014)
    axes[0].set_xlabel('Accuracy (%) | higher is better')
    axes[1].set_xlabel('Mean log loss | lower is better')
    for ax in axes:
        ax.grid(axis='x', alpha=.16)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Round 14: chart exposure and published serve directions', fontsize=16, weight='bold', y=.96)
    fig.text(.5, .915, 'All 2,588 targets retained; direction content is compared with the same chart-exposure controls.', ha='center', fontsize=9)
    fig.text(.5, .025, 'Conditional Git publication timing and noisy provider counts. Reused 2023 is exploratory; market inputs differ.', ha='center', fontsize=9)
    fig.subplots_adjust(left=.30, right=.98, top=.86, bottom=.11, wspace=.18)
    fig.savefig(OUT / 'round14_comparison.png', dpi=170, facecolor='white')
    plt.close(fig)
    by_name = scores.set_index('model')
    original, coverage, direction = (by_name.loc[name] for name in ('original', 'chart_coverage', 'chart_direction'))
    matched = pd.read_csv(DATA / 'matched_controls.csv')
    gate = frozen['procedure_gate']
    cov = qualification['coverage_by_year']['2023']
    goal = '有候选达到数字门槛，仍需核对冻结推荐和完整成功条件。' if scores.correct.ge(1812).any() else '本轮没有达到1,812场正确，70%目标未完成。'
    body = f'''# 第十四轮：历史发球方向是否提供额外信息

在完整2,588场2023比赛上，原样条、加入chart曝光、再加入方向组成分别判对
**{int(original.correct)} / {int(coverage.correct)} / {int(direction.correct)}场**，
准确率 **{original.accuracy:.3%} / {coverage.accuracy:.3%} / {direction.accuracy:.3%}**，
log loss为 **{original.mean_log_loss:.6f} / {coverage.mean_log_loss:.6f} / {direction.mean_log_loss:.6f}**。
{goal} 冻结推荐是 **{frozen['recommendation']}**。

这是有条件的来源试验：Git公开时点使用已声明代理，provider计数保留已知噪声，
不是独立归档认证，也不是全量逐分精确重建。旧326列与评价目标全部不变。

## 完整队列对比

{table(display[['model','information_regime','correct','accuracy','mean_log_loss','additional_correct_for_70']])}

![第十四轮对比](round14_comparison.png)

市场行仅为以前的不同信息条件参照，未在本轮重训；最高opening观察行未被选中。
不能用有chart的子集替代完整分母，也不能将新增方向字段的效果称为因果战术优势。

## 预先固定的选择与配对

2020–2021选择 **{gate['early_selection']['choice']}**，其2022相对R4净增
**{gate['net_correct']:+d}/2,528**，固定门槛至少+13且loss增加≤.005。
程序为 **{gate['procedure']}**；独立记录的pooled选择为
**{frozen['pooled_selection']['choice']}**。所有选择及OOF哈希在新2023拟合前固定。

{table(matched.loc[matched.year.eq(2023), ['candidate','control','candidate_correct','control_correct','net_correct','loss_change','classifications_changed']])}

全部逐年配对见[matched_controls.csv](models/matched_controls.csv)，前推分数见
[temporal_cv.csv](models/temporal_cv.csv)，日期块探索性区间见[summary.json](models/summary.json)。
区间不校正全部多轮搜索，也不能完全处理跨日期球员依赖。

## 新信息与来源覆盖

51个历史metadata-path快照逐目标按自身T−21选择；一个早期快照当时无该统计文件。
合格来源有 **{qualification['qualified_snapshot_chart_pairs']:,}个快照×比赛**，
不是这么多独立比赛。2023双方有chart **{cov['both_players_have_chart']:,}场**，
至少一方 **{cov['either_player_has_chart']:,}场**；全部2,588场保留。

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
.venv/bin/python -m scripts.train_mcp_round14 --output /tmp/atp-round14-reproduction --approved-protocol-sha256 {registry['protocol_sha256']}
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
'''
    (OUT / 'overview.md').write_text(body)
    notebook = nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell(rebase_links(body, OUT, ROOT)),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image\nroot=Path.cwd()\ndisplay(pd.read_csv(root/'results/round14/overview_comparison.csv'))"),
        nbformat.v4.new_code_cell("display(pd.read_csv(root/'results/round14/models/matched_controls.csv'))"),
        nbformat.v4.new_code_cell("display(Image(filename=str(root/'results/round14/round14_comparison.png')))"),
    ], metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    NotebookClient(notebook, timeout=120, kernel_name='python3', resources={'metadata': {'path': str(ROOT)}}).execute()
    nbformat.write(notebook, ROOT / 'round14.ipynb')
    html, _ = HTMLExporter().from_notebook_node(notebook)
    (ROOT / 'round14.html').write_text(html)
    print(f'Rendered {len(display)} comparisons and three executed notebook cells.')


if __name__ == '__main__':
    main()
