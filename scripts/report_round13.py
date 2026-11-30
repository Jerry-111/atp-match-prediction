"""Render the audited same-input-history Elo ordering experiment."""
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

OUT=ROOT/'results/round13'
DATA=OUT/'ordering'
LABELS={
    'rank_reference':'Rank baseline',
    'previous_probability_recommendation':'R4 historical reference',
    'old_date_batch':'Spline / original date batches',
    'safe_event_round_batch':'Spline / historical knockout rounds',
    'raw_k32_old_date_batch':'Raw Elo K32 / date batches',
    'raw_k32_safe_event_round_batch':'Raw Elo K32 / knockout rounds',
    'previous_round5_exploration':'R5 frozen accuracy exploration',
    'market_lambda1':'Train-market supervision (prior)',
    'history_linear_C0.03_alpha1':'Current opening + history (unselected)',
    'raw_market':'Current latest quote (prior)',
}


def read(path):
    return json.loads(path.read_text())


def main():
    original=pd.read_csv(ROOT/'results/round3/development_targets.csv')
    rows=original.loc[original.season.eq(2023)]
    comparison=pd.read_csv(DATA/'validation_comparison.csv')
    predictions=pd.read_csv(DATA/'validation_predictions.csv')
    verify_scores(comparison,predictions,rows)
    audit=read(DATA/'artifact_audit.json')
    if audit['status']!='passed':raise ValueError('Independent artifact audit must pass')
    registry,frozen,summary,metadata=(read(DATA/name) for name in
        ['search_registry.json','frozen_selection.json','summary.json','feature_metadata.json'])
    if summary['final_test_evaluated'] or sha256(DATA/'frozen_selection.json')!=summary['frozen_selection_sha256']:
        raise ValueError('Freeze or final-test embargo changed')
    matched=pd.read_csv(DATA/'matched_controls.csv')
    final_matched=matched.loc[matched.year.eq(2023)]
    prior=pd.read_csv(ROOT/'results/round12/overview_comparison.csv')
    prior=prior.loc[prior.model.isin(['market_lambda1','history_linear_C0.03_alpha1','raw_market'])]
    records=[]
    for row in comparison.to_dict('records'):
        row.update(branch='ordering',information_regime='原T−21历史输入')
        records.append(row)
    for row in prior.to_dict('records'):
        records.append({k:row[k] for k in ['model','matches','correct','accuracy','mean_log_loss','brier','branch','information_regime']})
    display=pd.DataFrame(records).set_index('model').loc[list(LABELS)].reset_index()
    if not display.matches.eq(2588).all():raise ValueError('Full evaluation cohort changed')
    display['additional_correct_for_70']=1812-display.correct
    display.to_csv(OUT/'overview_comparison.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(16,8),sharey=True,gridspec_kw={'width_ratios':[1.3,1]})
    yy=np.arange(len(display));colors=['#367d73' if 'safe_event' in n else '#738399' for n in display.model]
    axes[0].barh(yy,100*display.accuracy,color=colors,height=.65)
    axes[1].scatter(display.mean_log_loss,yy,c=colors,s=55)
    for i,row in display.iterrows():
        axes[0].text(100*row.accuracy+.1,i,f'{row.accuracy:.2%} ({int(row.correct)})',va='center',fontsize=9)
        axes[1].text(row.mean_log_loss+.0008,i,f'{row.mean_log_loss:.5f}',va='center',fontsize=9)
    axes[0].set_yticks(yy,[LABELS[n] for n in display.model]);axes[0].invert_yaxis()
    axes[0].set_xlim(min(60.8,100*display.accuracy.min()-1),max(71.5,100*display.accuracy.max()+2))
    axes[0].axvline(70,color='#a94141',linestyle='--');axes[0].set_xlabel('Accuracy (%) | higher is better')
    axes[1].set_xlim(display.mean_log_loss.min()-.004,display.mean_log_loss.max()+.011)
    axes[1].set_xlabel('Mean log loss | lower is better')
    for ax in axes:
        ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Round 13: replaying eligible historical knockout rounds',fontsize=16,weight='bold',y=.96)
    fig.text(.5,.915,'Same 2,588 targets and T-minus-21 history. Only core-Elo update order and its dependent fields change.',ha='center',fontsize=9)
    fig.text(.5,.025,'No new match timestamps or current-event results. Reused 2023 validation is exploratory; market references differ.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.32,right=.97,top=.87,bottom=.11,wspace=.14)
    fig.savefig(OUT/'round13_comparison.png',dpi=170,facecolor='white');plt.close(fig)
    by_name=comparison.set_index('model');selected=by_name.loc[frozen['recommendation']]
    pooled=by_name.loc[frozen['pooled_selection']['choice']];new=by_name.loc['safe_event_round_batch'];old=by_name.loc['old_date_batch']
    gate=frozen['procedure_gate'];policy=metadata['new_advanced_metadata']
    numeric_goal=bool(comparison.correct.ge(1812).any())
    goal_text=('有候选达到数字门槛，仍须按冻结推荐与完整交付核对成功条件。' if numeric_goal
               else '没有候选达到1,812场正确，70%目标尚未完成。')
    body=f'''# 第十三轮：历史淘汰赛轮次更新

在相同T−21历史和完整2,588场2023目标上，按轮次重放的样条模型判对
**{int(new.correct)}场（{new.accuracy:.3%}）**，相对原批量更新模型净变
**{int(new.correct-old.correct):+d}场**；log loss由 **{old.mean_log_loss:.6f}** 变为
**{new.mean_log_loss:.6f}**。{goal_text}
本轮最终规则推荐 **{frozen['recommendation']}**，为 **{int(selected.correct)}/2,588**。

## 同一队列的对照

{table(display[['model','information_regime','correct','accuracy','mean_log_loss','additional_correct_for_70']])}

![第十三轮对比](round13_comparison.png)

市场三行保留其原信息条件与选择身份；最高旧opening+history观察行没有被开发期选择。
排名基准和原始K32也在同一完整比赛集上评价，不能把覆盖或容易子集当作分母。

## 冻结选择和配对变化

2020–2021选择 **{gate['early_selection']['choice']}**；2022相对R4净变
**{gate['net_correct']:+d}/2,528**，固定门槛为至少+13且loss增加≤.005。
gate为 **{gate['procedure']}**。独立记录的pooled选择
**{frozen['pooled_selection']['choice']}** 在2023为 **{int(pooled.correct)}场**、
loss **{pooled.mean_log_loss:.6f}**。全部选择在2023拟合/评分前写入并绑定哈希。
两条raw K32只作描述性配对，不参与选择；没有混合、K值或阈值搜索。

{table(final_matched[['candidate','control','candidate_correct','control_correct','net_correct','loss_change','classifications_changed']])}

完整2020–2022结果见[temporal_cv.csv](ordering/temporal_cv.csv)，全部逐年配对见
[matched_controls.csv](ordering/matched_controls.csv)，日期块区间见
[summary.json](ordering/summary.json)。这些都是多轮搜索后的探索性开发证据，
区间不充分处理跨日期球员相关性，也不校正全部反复搜索。

## 实际改变了什么

原75列advanced block重建最大绝对误差为 **{metadata['old_reconstruction_max_absolute_error']:.3g}**；
原控制仍直接使用冻结326列。新分支只替换21列：三组K的整体/场地/收缩/混合Elo差、
K32均值与趋势、两类三个窗口的残差，以及best-of-five×K32。其余305列逐位不变。
两支重新拟合相同199输入、256维样条设计，训练行、C=.01、半衰期3年相同，总计8次拟合。
Glicko、WElo、跨级别和点统计等独立模块继续保留其原定义。

原历史共 **{metadata['source_rows']:,}行、{policy['edition_count']:,}个赛事版本**，
其中 **{policy['applied_round_edition_count']:,}个赛事**使用轮次更新。
RR、未知轮次、同轮重复球员或输球后再进入更晚轮次的事件使用旧批量方式；
同日跨赛事共享球员时全日回退。理由计数为 `{json.dumps(policy['fallback_reason_counts'],ensure_ascii=False)}`。
同一赛事可同时对应多个理由，不能把这些计数相加当作不同赛事数。
同一赛事出现不同日期/场地直接报错，防止未来片段影响较早状态。缺轮次或bye不补造比赛。

轮次提供的是已完赛历史的偏序，**不是真实比赛时间**。所有历史时间仍是原赛事名义日期，
没有缩短21天滞后，没有增加当前赛事结果。期内批量更新本来就是合理模型假设；
本轮不能称为已证明的程序bug修复。相同初始强度的平衡淘汰签表也可以两种更新完全一致。
[一手方法证据与反例](../../docs/research/round13_ordering_evidence.md)解释了这些边界。

## 复跑与核验

在原依赖及R5输入已复建的环境中，使用一个新的输出目录：

```bash
.venv/bin/python -m scripts.train_round_order_round13 --output /tmp/atp-round13-reproduction --approved-protocol-sha256 {registry['protocol_sha256']}
.venv/bin/python -m scripts.audit_round_order_round13 --output /tmp/atp-round13-reproduction
.venv/bin/python -m scripts.report_round13
```

第二条审计新复跑目录；第三条报告命令仍呈现仓库原冻结产物，不自动切换至复跑目录。
既有输出目录非空时拒绝覆盖。
模型位于ordering/model_2020.joblib至model_2023.joblib及frozen_models.joblib；
feature_replacements.npz保留21列可重建输入，权重和此矩阵在本地保存、哈希绑定。
OOF、2023概率、来源策略、冻结选择与报告均完整保留。

仅推断使用`--predict-features`和`--predict-round-features`两个CSV，各须包含相同顺序的
唯一match_id以及326个历史字段。命令不重新优化，也不从目标标签构造特征。
[独立审计](ordering/artifact_audit.json)与[测试记录](verification.json)说明核验范围；
重载预测不等于重演优化过程，核心Elo独立重建不等于重建全部旧326字段。
2024–2025最终测试始终封存。

[固定协议](../../docs/research/round13_ordering_protocol.md) ·
[独立结果解释](../../docs/research/round13_ordering_findings.md) ·
[运行前就绪记录](pre_fit_readiness.json)
'''
    (OUT/'overview.md').write_text(body)
    notebook=nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell(rebase_links(body,OUT,ROOT)),
        nbformat.v4.new_code_cell("from pathlib import Path\nimport pandas as pd\nfrom IPython.display import display, Image\nroot=Path.cwd()\ndisplay(pd.read_csv(root/'results/round13/overview_comparison.csv'))"),
        nbformat.v4.new_code_cell("display(pd.read_csv(root/'results/round13/ordering/matched_controls.csv'))"),
        nbformat.v4.new_code_cell("display(Image(filename=str(root/'results/round13/round13_comparison.png')))"),
    ],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    NotebookClient(notebook,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    nbformat.write(notebook,ROOT/'round13.ipynb');html,_=HTMLExporter().from_notebook_node(notebook)
    (ROOT/'round13.html').write_text(html)
    print(f'Rendered {len(display)} rows and three executed report cells.')


if __name__=='__main__':
    main()
