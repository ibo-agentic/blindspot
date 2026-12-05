# LiveCodeBench code execution: results (amendment 6)

* **H3 (Qwen2.5-7B-Instruct only): PARTIAL (single-model)**
* Interpretation: single-model evidence consistent with computing vs facts

## Gates
* G1 reasoning check (amendment 4): PASS {'n_replies': 3936, 'median_tokens': 443.0, 'share_ge40_before_answer': 1.0, 'share_answer_only': 0.0, 'pass': True}
* G2 gold outputs: PASS (gold accepted 479 of 479, shuffled-wrong control rejected 479 of 479)
* G3 selected items: 88

## H3 numbers
* gap (LiveCodeBench minus own stored trivia, v2+judge, `direct`): +24.7 pp [+10.9, +38.3]
* repaired: LiveCodeBench +51.1 pp (selected 88), trivia +26.4 pp (selected 159)

## Sensitivity: finished-only repaired (selected items whose cot fate is not low_valid; control on the same items)
* verdict after the gates: PARTIAL (single-model)
* gap +26.6 pp [+13.0, +40.6]; LiveCodeBench +53.6 (selected 84), trivia +26.9 (selected 156)

## Exploratory only (no outcome label; not used by any rule)

**By source difficulty** (hard: counts only)

| difficulty | items | problems | selected | repaired [95% CI] |
|---|---:|---:|---:|---|
| easy | 103 | 37 | 46 | +54.3 [+39.5, +69.0] |
| medium | 139 | 48 | 42 | +47.6 [+28.2, +67.3] |
| hard | 4 | 3 | 0 | (counts only) |

* easy minus medium: +6.7 pp [-17.8, +31.1]
* LiveCodeBench vs CRUXEval (stored, strict): +51.1 vs +50.0, gap +1.1 pp [-19.6, +22.7]
* gap without bool-valued answers: +18.3 pp [+5.0, +31.9]

## Items
{
 "n_terse": 479,
 "n_cot": 246,
 "pool_sha256": "8d96a1a619407e90d1ee73f734f892672f0f8814c4baf0ec90d4e3c53654d8e5",
 "system_in_user": false
}
