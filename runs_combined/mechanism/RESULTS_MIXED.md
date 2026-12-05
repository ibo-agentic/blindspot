# 2Wiki mixed task: result (amendment 5)

Recorded 2026-12-05. Source of every number: `RESULTS_MIXED_SEALED.md`, Part A, and `mixed_blind_audit_score.json`. No analysis was rerun and no rule or label was changed.

## Blind judge audit and choice of grader

60 rows, labelled by hand: 5 correct, 52 incorrect, 3 ambiguous (ambiguous counts as not correct).

| audit quantity | value [95% CI] |
|---|---|
| weighted false-accept | 9.7% [8.3, 10.7] |
| weighted false-reject | 0.0% |
| precision | 16.0% |
| kappa | 0.253 |

The frozen rule makes v2 primary only if the weighted false-accept is above 10%. It is 9.7%, so **v2+judge is primary and Part A is the result**. Part A calls v2+judge "provisional" because it was produced before the audit; the audit now confirms it.

## Result (v2+judge, strict parsing)

| hypothesis | verdict |
|---|---|
| H1 (primary): repaired is higher when both single-hop facts are known | **SUPPORTS** |
| H2 (secondary): trivia < mixed < computing | **FAILS-low** (G_T <= 0: mixed is no more repairable than trivia) |

**H1.** Pooled difference, both known minus not both known: **+27.0 pp [+13.8, +40.7]**.

| model | repaired, both known (pp) | repaired, not both known (pp) | D (pp) | selected items, both known / not both known |
|---|---:|---:|---:|---|
| Qwen2.5-7B-Instruct | +35.7 | +11.0 | +24.7 | 28 / 564 |
| Llama-3.1-8B-Instruct | +40.0 | +10.7 | +29.3 | 25 / 122 |

**H2.** Pooled repaired: trivia +26.8, mixed +15.2, computing +70.5 pp. G_T (mixed minus trivia) **-11.6 pp [-18.9, -4.2]**; G_C (computing minus mixed) **+55.4 pp [+49.1, +62.0]**.

| model | trivia (pp) | mixed (pp) | computing (pp) | order |
|---|---:|---:|---:|---|
| Qwen2.5-7B-Instruct | +26.4 | +12.8 | +68.9 | broken |
| Llama-3.1-8B-Instruct | +27.1 | +17.5 | +72.1 | broken |

## Sensitivity rows (pre-specified)

| row | H1 pooled difference (pp) | H1 verdict | G_T (pp) | G_C (pp) | H2 verdict |
|---|---|---|---|---|---|
| main: v2+judge | +27.0 [+13.8, +40.7] | SUPPORTS | -11.6 [-18.9, -4.2] | +55.4 [+49.1, +62.0] | FAILS-low |
| v2 grader | +21.0 [+5.7, +38.0] | SUPPORTS | -8.8 [-13.4, -4.1] | +61.6 [+55.9, +67.8] | FAILS-low |
| finished-only (v2+judge) | +28.2 [+14.1, +42.4] | SUPPORTS | -13.6 [-22.2, -5.0] | +53.1 [+46.6, +59.9] | FAILS-low |

**The verdicts are the same under both graders** and in the finished-only row, so the grader choice does not change either verdict.

## Limitations

1. **Small both-known group:** 28 (Qwen) + 25 (Llama) selected items.
2. **The false-accept rate is close to the threshold:** 9.7% against 10%, and its CI [8.3, 10.7] includes values above 10%.
3. **The judge is weak on this task:** precision 16.0%, kappa 0.253.
4. **A single annotator** labelled the audit.
5. **Llama often omits the answer line:** valid terse 78.6%, valid cot 75.4%.

The breakdowns that amendment 5 lists as not computed by the frozen script (consensus broken, item type, answer kind, per-relation counts) are not in this file.
