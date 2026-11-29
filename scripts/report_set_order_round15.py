"""Render audited Round 15 artifacts without fitting or choosing a model."""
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

from scripts.report_round7 import verify_scores, rebase_links
from scripts.report_round11 import table
from scripts.train_models import ROOT, sha256

OUT = ROOT / 'results/round15'
DATA = OUT / 'models'
MODES = ('original', 'unordered', 'real_order', 'pseudo_order')
REFERENCE = 'previous_probability_recommendation'
PRIOR_NAMES = ('raw_k32_old_date_batch', 'market_lambda1',
               'history_linear_C0.03_alpha1', 'raw_market')
LABELS = {
    'rank_reference': 'Rank baseline',
    'raw_k32_old_date_batch': 'Raw overall Elo K32',
    REFERENCE: 'R4 historical reference',
    'original': 'Matched original spline',
    'unordered': 'Spline + unordered set controls',
    'real_order': 'Spline + true set-order residuals',
    'pseudo_order': 'Spline + fixed pseudo-order residuals',
    'previous_round5_exploration': 'R5 frozen accuracy exploration',
    'market_lambda1': 'Train-market supervision (prior)',
    'history_linear_C0.03_alpha1': 'Current opening + history (unselected)',
    'raw_market': 'Current latest quote (prior)',
}


def read(path):
    return json.loads(path.read_text())


def audited_inputs():
    """The audit gate precedes any reading or re-scoring of model predictions."""
    audit = read(DATA / 'artifact_audit.json')
    if audit.get('status') != 'passed' or audit.get('final_test_evaluated') is not False:
        raise ValueError('Independent model audit must pass with the final test sealed')
    # Bind reporting to the exact files reviewed by the independent auditor.
    for name, digest in audit['artifact_sha256'].items():
        if sha256(DATA / name) != digest:
            raise ValueError('Audited model artifact changed: ' + name)
    registry, frozen, summary = (read(DATA / name) for name in
                                ('search_registry.json', 'frozen_selection.json', 'summary.json'))
    if (summary.get('final_test_evaluated') is not False
            or frozen.get('final_test_evaluated') is not False
            or registry.get('final_test_evaluated') is not False
            or frozen.get('selection_before_2023') is not True
            or summary.get('pseudo_used_for_selection') is not False
            or summary.get('global_fits') != 16
            or sha256(DATA / 'frozen_selection.json') != summary['frozen_selection_sha256']):
        raise ValueError('Frozen decision, candidate policy or final-year seal changed')
    if tuple(registry['modes']) != MODES or 'pseudo_order' in registry['candidates']:
        raise ValueError('The four fixed structures and report-only pseudo control are required')
    qualification = read(OUT / 'source_qualification.json')
    source_audit = read(OUT / 'feature_artifact_audit.json')
    if (source_audit.get('status') != 'passed'
            or source_audit.get('target_rows') != 36421
            or sha256(OUT / 'source_qualification.json') != registry['source_qualification_sha256']
            or sha256(OUT / 'feature_artifact_audit.json') != registry['source_feature_audit_sha256']):
        raise ValueError('Independent source/feature audit or source qualification changed')
    scores = pd.read_csv(DATA / 'validation_comparison.csv')
    predictions = pd.read_csv(DATA / 'validation_predictions.csv')
    expected = {*MODES, REFERENCE, 'rank_reference', 'previous_round5_exploration'}
    if len(scores) != 7 or set(scores.model) != expected:
        raise ValueError('Exactly four experiments and three contextual controls are required')
    targets = pd.read_csv(ROOT / 'results/round3/development_targets.csv')
    verify_scores(scores, predictions, targets.loc[targets.season.eq(2023)])
    matched = pd.read_csv(DATA / 'matched_controls.csv')
    cv = pd.read_csv(DATA / 'temporal_cv.csv')
    return audit, registry, frozen, summary, qualification, scores, matched, cv


def comparison_table(scores):
    rows = []
    for row in scores.to_dict('records'):
        row.update(branch='set_order', information_regime='原T−21历史输入')
        rows.append(row)
    prior = pd.read_csv(ROOT / 'results/round14/overview_comparison.csv')
    selected = prior.loc[prior.model.isin(PRIOR_NAMES)]
    if len(selected) != 4 or selected.model.duplicated().any():
        raise ValueError('Four distinct audited prior references required')
    for row in selected.to_dict('records'):
        item = {key: row[key] for key in ('model', 'matches', 'correct', 'accuracy',
                                         'mean_log_loss', 'brier', 'branch', 'information_regime')}
        item['recommended'] = False
        rows.append(item)
    display = pd.DataFrame(rows).set_index('model').loc[list(LABELS)].reset_index()
    if len(display) != 11 or not display.matches.eq(2588).all():
        raise ValueError('All eleven comparisons must retain the full 2,588 targets')
    display['additional_correct_for_70'] = np.maximum(0, 1812 - display.correct).astype(int)
    return display


def plot_comparison(display):
    fig, axes = plt.subplots(1, 2, figsize=(17, 8.8), sharey=True)
    yy = np.arange(len(display))
    palette = {'real_order': '#247c72', 'pseudo_order': '#a275a8', 'unordered': '#bd873e'}
    colors = [palette.get(name, '#738399') for name in display.model]
    axes[0].scatter(100 * display.accuracy, yy, c=colors, s=65, zorder=3)
    axes[1].scatter(display.mean_log_loss, yy, c=colors, s=65, zorder=3)
    for i, row in display.iterrows():
        axes[0].text(100 * row.accuracy + .12, i,
                     f'{row.accuracy:.2%} ({int(row.correct)})', va='center', fontsize=9)
        axes[1].text(row.mean_log_loss + .0008, i,
                     f'{row.mean_log_loss:.5f}', va='center', fontsize=9)
    axes[0].set_yticks(yy, [LABELS[name] for name in display.model])
    axes[0].invert_yaxis()
    axes[0].axvline(70, color='#a94141', linestyle='--', linewidth=1.2)
    axes[0].set_xlim(min(62, 100 * display.accuracy.min() - 1),
                     max(71.5, 100 * display.accuracy.max() + 2))
    axes[1].set_xlim(display.mean_log_loss.min() - .004, display.mean_log_loss.max() + .014)
    axes[0].set_xlabel('Accuracy (%) | higher is better')
    axes[1].set_xlabel('Mean log loss | lower is better')
    for ax in axes:
        # Separate the two historical-market conditions from ordinary history inputs.
        ax.axhline(7.5, color='#888888', linestyle=':', linewidth=.8)
        ax.axhline(8.5, color='#888888', linestyle=':', linewidth=.8)
        ax.grid(axis='x', alpha=.16)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Round 15: historical set-result paths', fontsize=17, weight='bold', y=.965)
    fig.text(.5, .923,
             'All 2,588 targets; fixed 0.5 threshold. True and pseudo order share the same composition controls.',
             ha='center', fontsize=9)
    fig.text(.5, .025,
             '16 fixed fits; pseudo order is never selected. Market rows use different information. Reused 2023 is exploratory.',
             ha='center', fontsize=9)
    fig.subplots_adjust(left=.31, right=.98, top=.87, bottom=.11, wspace=.18)
    fig.savefig(OUT / 'round15_comparison.png', dpi=170, facecolor='white')
    plt.close(fig)


def interval_table(summary):
    rows = []
    for pair, values in summary['matched_intervals'].items():
        accuracy, loss = values['accuracy'], values['log_loss']
        rows.append({'comparison': pair,
                     'accuracy_gain_pp': 100 * accuracy['accuracy_improvement'],
                     'accuracy_95pct_pp': f"[{100*accuracy['ci95'][0]:+.3f}, {100*accuracy['ci95'][1]:+.3f}]",
                     'log_loss_reduction': loss['mean_log_loss_reduction'],
                     'loss_reduction_95pct': f"[{loss['ci95'][0]:+.6f}, {loss['ci95'][1]:+.6f}]"})
    return pd.DataFrame(rows)


def report_text(display, registry, frozen, summary, qualification, scores, matched, cv):
    by_name = scores.set_index('model')
    ordered = [by_name.loc[name] for name in MODES]
    real = by_name.loc['real_order']
    unordered = by_name.loc['unordered']
    pseudo = by_name.loc['pseudo_order']
    gate = frozen['procedure_gate']
    cov = qualification['coverage_by_year']['2023']
    counts = ' / '.join(str(int(row.correct)) for row in ordered)
    accuracies = ' / '.join(f'{row.accuracy:.3%}' for row in ordered)
    losses = ' / '.join(f'{row.mean_log_loss:.6f}' for row in ordered)
    best = int(scores.loc[scores.model.isin(MODES), 'correct'].max())
    goal = (f'本轮四条实验概率最多判对{best:,}场，距1,812场还差{1812-best}场，70%目标未完成。'
            if best < 1812 else
            '本轮至少一条实验概率达到1,812场的数字门槛；这不等于冻结推荐或独立泛化验证通过。')
    decision = ('2022升级门槛通过，按预先固定程序采用pooled选择。'
                if gate['procedure'] == 'adopt_accuracy_model' else
                '2022升级门槛未通过，继续保留R4历史推荐。')
    widths = pd.DataFrame([
        {'structure': name, 'added_fields': added, 'design_width': width,
         'selection_role': role}
        for name, added, width, role in [
            ('original', 0, 256, 'eligible'), ('unordered', 18, 274, 'eligible'),
            ('real_order', 20, 276, 'eligible'), ('pseudo_order', 20, 276, 'report only')]])
    census = pd.DataFrame([{'source_format_length': name, 'matches': count}
                           for name, count in qualification['format_length_counts'].items()])
    return f'''# 第十五轮：历史盘序是否增加预测信息

在同一完整2,588场2023比赛上，**原模型 / 无序组成控制 / 真实盘序 / 固定伪盘序**分别判对
**{counts}场**，准确率 **{accuracies}**，log loss为 **{losses}**。
{goal} 冻结推荐是 **{frozen['recommendation']}**。{decision}

真实盘序相对无序控制的正确数变化为 **{int(real.correct-unordered.correct):+d}场**、
log loss变化为 **{real.mean_log_loss-unordered.mean_log_loss:+.6f}**；
相对同容量伪盘序分别为 **{int(real.correct-pseudo.correct):+d}场**、
**{real.mean_log_loss-pseudo.mean_log_loss:+.6f}**。这里loss变化为候选减控制，负值较好。
这些是重复使用2023后的探索比较，不是SOTA或独立泛化证据。

## 完整队列及不同信息条件

{table(display[['model','information_regime','correct','accuracy','mean_log_loss','brier','additional_correct_for_70']])}

![第十五轮对比](round15_comparison.png)

前八行使用原T−21历史条件；历史市场监督行与当前opening/latest报价行另列。
四条市场或raw Elo参照直接保留上一轮已审核结果，未在本轮重训。
最高opening观察行仍是**未选中**的历史探索结果，不因它在此表领先而替换推荐。
原R5准确率探索也只是参照。每行分母均为2,588，阈值固定.5，不按历史覆盖筛目标。

## 冻结选择与前推比较

2020–2021先选择 **{gate['early_selection']['choice']}**，在2022相对R4净增
**{gate['net_correct']:+d}/2,528**（候选{gate['candidate_correct']}场、R4 {gate['reference_correct']}场）。
2022 log loss为 **{gate['candidate_log_loss']:.6f} / {gate['reference_log_loss']:.6f}**；
升级必须净增至少13场，且loss增加不超过.005。
程序结果是 **{gate['procedure']}**；pooled 2020–2022选择是
**{frozen['pooled_selection']['choice']}**，只有通过上述门槛才采用它。
伪盘序不参与early、pooled或推荐选择。新2023拟合前已保存并哈希绑定OOF与决策。

{table(cv[['year','model','rows','correct','accuracy','mean_log_loss']])}

本轮四结构 × 四年份 = **{summary['global_fits']}次全局拟合**，没有新增混合、窗口、种子或阈值搜索。
原326字段逐值保全，共享学习器、训练行、三年权重、变换和正则设置保持一致。
全部22个新字段可构建，但真实和伪模型各只使用18共同字段加各自两项残差。

{table(widths)}

## 配对增量与解释边界

{table(matched.loc[matched.year.eq(2023), ['candidate','control','candidate_correct','control_correct','net_correct','loss_change','classifications_changed']])}

{table(interval_table(summary))}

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

在最大允许cutoff {qualification['maximum_history_cutoff']}之前，合格旧Tour历史有
**{qualification['eligible_history_matches']:,}场**，其中可解析 **{qualification['parsed_history_matches']:,}场**，
不支持的比分 **{qualification['unparsed_history_matches']}场**。未解析历史保留缺失计数，不删除目标。
可变prefix历史 **{qualification['variable_prefix_matches']:,}场**，固定伪排列实际改变
**{qualification['pseudo_changed_matches']:,}场的盘W/L序列**；并非仅hash位置或games tuple变化，
也不是所有来源均产生新的顺序信息。

{table(census)}

2023双方有可解析历史 **{cov['both_parsed_history']:,}场**、至少一方
**{cov['either_parsed_history']:,}场**；双方有可变prefix历史 **{cov['both_variable_prefix_history']:,}场**，
双方有BO5五盘历史 **{cov['both_five_set_history']:,}场**。覆盖都按每个目标自己的窗口计算。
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
.venv/bin/python -m scripts.train_set_order_round15 --output /tmp/atp-round15-reproduction --approved-protocol-sha256 {registry['protocol_sha256']}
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
'''


def main():
    _, registry, frozen, summary, qualification, scores, matched, cv = audited_inputs()
    display = comparison_table(scores)
    display.to_csv(OUT / 'overview_comparison.csv', index=False)
    plot_comparison(display)
    body = report_text(display, registry, frozen, summary, qualification, scores, matched, cv)
    (OUT / 'overview.md').write_text(body)
    notebook = nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell(rebase_links(body, OUT, ROOT)),
        nbformat.v4.new_code_cell(
            "from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image\n"
            "root=Path.cwd()\ndisplay(pd.read_csv(root/'results/round15/overview_comparison.csv'))"),
        nbformat.v4.new_code_cell(
            "display(pd.read_csv(root/'results/round15/models/temporal_cv.csv'))\n"
            "display(pd.read_csv(root/'results/round15/models/matched_controls.csv'))"),
        nbformat.v4.new_code_cell(
            "display(Image(filename=str(root/'results/round15/round15_comparison.png')))"),
    ], metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    NotebookClient(notebook, timeout=120, kernel_name='python3',
                   resources={'metadata': {'path': str(ROOT)}}).execute()
    nbformat.write(notebook, ROOT / 'round15.ipynb')
    html, _ = HTMLExporter().from_notebook_node(notebook)
    (ROOT / 'round15.html').write_text(html)
    print(f'Rendered {len(display)} comparisons and three executed notebook cells.')


if __name__ == '__main__':
    main()
