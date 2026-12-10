# Judge audit for amendment 8, trivia (AUDIT_QWEN3_TRIVIA_PROTOCOL.md)

Protocol sha256 f8948f229bd280126cf510a0f2f8004b0502b3537d3af3da826a2d6555093fad. 80 hand-labelled judge-only accepts (40 per arm, seed 20261210); bootstrap 2000 draws, seed 1.

## Audit label: **trivia advantage survives the audit**

Frozen H8 label of amendment 8 (unchanged): **native thinking repairs facts beyond CoT prompting**, H8 = +9.7 [+6.0, +13.5] pp.

## Judge precision on judge-only accepts (ambiguous counts as not correct)

| arm | labelled | correct | incorrect | ambiguous | precision [Wilson 95% CI] | false-accept [Wilson 95% CI] |
|---|---:|---:|---:|---:|---|---|
| direct_think | 40 | 11 | 29 | 0 | 27.5% [16.1, 42.8] | 72.5% [57.2, 83.9] |
| cot_nothink | 40 | 12 | 28 | 0 | 30.0% [18.1, 45.4] | 70.0% [54.6, 81.9] |

False-accept difference think - CoT: +2.5 [-16.9, +21.7] pp (Newcombe hybrid score).

## Corrected d_trivia and H8 (pp)

| quantity | frozen value [95% CI] | corrected [95% CI] |
|---|---|---|
| d_trivia | +10.3 [+5.4, +15.2] | +7.7 [+2.3, +13.4] |
| H8 | +9.7 [+6.0, +13.5] | +8.3 [+4.7, +12.2] |

Corrected Facts = mean(corrected d_trivia, d_popqa) = +3.6; Computing = mean(d_code, d_gsm8k) = -4.7 (unchanged).

## Sensitivity (no decision): ambiguous counted as correct

Precision think 27.5%, CoT 30.0%; corrected d_trivia +7.7 [+2.3, +13.4]; corrected H8 +8.3 [+4.7, +12.2].
