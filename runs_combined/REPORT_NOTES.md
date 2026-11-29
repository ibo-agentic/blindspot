# Report notes

PROBE COVERAGE IS STRICT-ONLY. A step enters the probe analysis only if its samples have a parsable `ANSWER:` line (strict labelling) and no voting tie. Steps whose replies are bare answers (no `ANSWER:` prefix) or are otherwise unparsable are dropped as low_valid and have NO hidden states, so the probe never sees them; lenient labelling cannot be probed without re-extracting hidden states on the GPU.

- Llama-3.1-8B-Instruct / strings / direct: 3% of steps dropped as low_valid before probing (1741 analysis rows).

- Llama-3.1-8B-Instruct / trivia / direct: 16% of steps dropped as low_valid before probing (1618 analysis rows).

- Qwen2.5-7B-Instruct / gsm8k / default: 19% of steps dropped as low_valid before probing (978 analysis rows).

- Qwen2.5-7B-Instruct / trivia / default: 16% of steps dropped as low_valid before probing (1598 analysis rows).

GSM8K CONCENTRATION IS ACCURACY-DRIVEN, so do not over-claim it. Under cot, wrong gsm8k answers do collide more often (collision +0.09 Qwen, +0.20 Llama on the same items), but at EQUAL accuracy terse and cot errors are equally concentrated (difficulty-matched check A: +0.04 [-0.02, +0.11] for both models, i.e. null). What is robust is the opposite direction: on trivia and on the execution toy tasks, cot DISPERSES wrong answers at matched difficulty.

The 'mixed-set' and 'flip' concentration columns are OUR approximation of the published 'set where diversity can change the outcome'; the abstract does not define it.

Cross-family comparisons also compare prompt styles: Qwen is graded on its default (terse) prompt, Llama on the `direct` (one-line) prompt.
