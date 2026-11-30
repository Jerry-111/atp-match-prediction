# Round 15 research decisions

The user explicitly requested continued optimization on 28 November 2026.
The focal question is which distinct information or learning mechanism can
improve full-cohort prematch predictions beyond the existing strong models.
The target remains at least 1,812 correct of 2,588 fixed 2023 matches at .5;
2024–2025 outcomes remain sealed. Fourteen rounds and their 2023 outcomes
are known anchors. New results are exploratory, not independent validation.
The automatic goal service reports `usageLimited`; this is authorized manual
work, not a resumed automatic service or a completed accuracy goal.

The coordinator applies scientific-brainstorming and its facilitation,
evaluation and responsible-AI references. Three AI collaborators first
generate independently, before receiving peers' new proposals or doing a
new literature search. Prior repository context is shared; this is not a
blind experiment or a human expert panel. The user owns the objective and
has already authorized bounded implementation and experiments.

Criteria are qualitative, ordered and declared before choosing: valid
information timing and identity; distinction from prior experiments;
an interpretable matched control and full-cohort reach; feasible computation
and data access; and informative negative evidence. No numerical votes,
weights or human consensus are fabricated. Timing, access and final-test
gates cannot be compensated by an attractive model idea.

## Independent coordinator proposals

| ID | Idea, prediction and strongest rival | Initial feasibility check |
| --- | --- | --- |
| C15-1 | Multiple-bookmaker disagreement/consensus may change close decisions beyond a single quote. Correlated prices or differing quote times could explain an apparent benefit. | Prior R12 already proposed it; that provider denied access and limits automated use. Retract as a new proposal and do not retry or bypass that source. |
| C15-2 | Compare proper Brier-score versus log-score fitting on the identical fixed spline design. Different weighting of uncertain examples under model misspecification may change the decision boundary. A worse calibrated boundary or regularization-scale mismatch is the strongest rival. | R5 has hinge/logistic/RFF comparisons, but no Brier-fitted head was found in the inspected learner. Needs primary-method evidence and matched curvature/penalty controls, not a broad loss grid. |
| C15-3 | Model within-match point overdispersion instead of treating all points as independent binomial evidence. It may prevent long atypical matches from dominating latent serve/return skills. A simple change in effective match weight or prior strength could explain any gain. | R8 joint points explicitly assumes IID points; a beta-binomial/equal-match control is distinct but introduces substantial as-of estimation and nuisance-parameter work. |

## Shared pool and evidence-aware revision

| Independent entry | Rival explanation / evidence check | Decision |
| --- | --- | --- |
| F15-1, also C15-3: within-match point overdispersion | R8 counts each service point in a binomial likelihood. A beta-binomial layer is distinct, but altered effective match weights and priors could explain changes, and better point forecasts need not change match winners. | Retain as an unfitted reserve requiring binomial, equal-match and overdispersion controls. |
| F15-2: historical set-result order | Whole-match margins and R9 match tokens omit within-match paths. Stopping rules, strength and deciding-match selection could generate apparent recovery effects. | Adopt the bounded path experiment below after source/feature readiness; no claim of a stable psychological trait. |
| A15-1: player × same-tournament residuals | Not identical to R8 common venue×style or R12 player effects. Sparse annual repeats, entry/draw selection and honest historical strength expectations remain problems. | Retain as a separate reserve with same-surface/exposure controls; no fit here. |
| A15-2: MCP return-depth composition | Distinct observation but owner, denominator, snapshots and historical-opponent confounding need a fresh family audit; ServeDirection qualification does not transfer. | Defer source acquisition and fitting. |
| A15-3: historical tiebreak conversion residuals | Small-sample variation, reaching-6–6 selection and special scoring formats could dominate an apparent clutch effect. | Low-priority reserve; no score parsing or fitting for this branch. |
| R15-L1: a few shared coefficients drift in time | McCormick et al. 2012 describe dynamic logistic coefficients, but discounting can resemble the existing recency weighting. No direct tennis benefit located. | Defer; a future comparison needs equally recent static refits and relative coefficient drift, not a renamed temperature. |
| R15-L2: MCP touch-stage hazards | A 2025 primary model distinguishes winner/continuation/error by touch stage; raw rallyCount alone misses error-ending touches. Volunteer selection, omitted opponent adjustment and a non-forward evaluation limit transfer. | Defer until separate source/measurement feasibility; no serve-plus-one advantage assumed. |
| C15-2: Brier versus log fitting | A bounded primary-source check confirms both are proper scores, not that either improves this tennis decision boundary. R5 already tested another surrogate family, so the possible increment is modest. | Retain as an unfitted objective comparison; avoid bundling a loss grid into the new-information test. |

The coordinator chooses F15-2 for new, widely available observations and a
small falsifiable control, not because collaborators agreed or a paper
promised a percentage gain. No numerical rankings were invented. The main
alternative preference was the research agent's touch-stage source pilot;
its greater measurement/acquisition burden is retained as the reason for
deferral, not an empirical rejection.

After initial generation, the research role checked primary literature and
reopened the interpretation. The audit role, which did not originate F15-2,
challenged the sufficient controls and pseudo-order design. The coordinator's
C15-post1 revision centers WW/LW counts per match against the exact mean over
all nonterminal-prefix permutations, holding the final set fixed. Audit and
research independently verified the algebra and its BO3 degeneracy. Most
BO3 variation encodes first-set/deciding-set paths; it cannot identify general
momentum. The original proposed five format/length exposures were expanded
to ten format/length/result cells before implementation to avoid an identified
unordered-composition omission.

The adopted four structures are original, unordered, unordered plus two true
path residuals, and unordered plus two fixed pseudo-order residuals. Eighteen
common controls and four alternative path fields yield 22 added columns.
The pseudo control is report-only and cannot enter model selection. A fixed
salt permits identity permutations, avoiding an invertible forced reversal.
No C/window/seed/prior/threshold/mixture grid is introduced. This is a
coordinator decision under the user's existing authorization, contingent on
explicit source/feature/code readiness before empirical fitting.

[The protocol](round15_set_order_protocol.md) fixes timing, fields, priors,
models, the reused development gate and artifacts. [The evidence review](round15_set_order_evidence.md)
records three primary papers, negative evidence, source access limits,
withdrawn-search-result exclusion, the independent algebra check and retained
confounding explanations. Source diagnostics are not predictive results.

Additional bounded method searches followed generation: `Gneiting Raftery
2007 strictly proper scoring rules prediction estimation Brier logistic loss
pdf` and `Buja Stuetzle Shen loss functions binary class probability estimation
scoring rules pdf 2005`. The primary [Gneiting–Raftery paper](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)
and [Buja–Stuetzle–Shen manuscript](https://sites.stat.washington.edu/wxs/Learning-papers/paper-proper-scoring.pdf)
were located; no exhaustive review or tennis superiority claim follows.
The research agent also checked [McCormick et al.](https://sites.stat.washington.edu/people/raftery/Research/PDF/McCormick2012.pdf)
and [Epasinghege Dona, Gill and Swartz](https://www.sfu.ca/~tswartz/papers/tennis_rally.pdf)
for the deferred dynamic-coefficient and touch-stage ideas.

Procedural software acknowledgement: Kassis, T., Agarwal, V., He, Y., Patel,
D., & Brueckner, A. M. (2026), *Scientific Agent Skills: A Library of Procedural
Knowledge for Research Agents*, [arXiv:2609.00065](https://arxiv.org/abs/2609.00065),
DOI [10.48550/arXiv.2609.00065](https://doi.org/10.48550/arXiv.2609.00065).
The primary record's authors, year and latest revision were checked again on
28 November local time (v2 dated 2 September). This acknowledges procedure,
not ATP forecasting evidence; the paper reports no task-level evaluation.
