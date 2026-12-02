# DIFFICULTY CHECK: does repair depend on item difficulty inside the computing cells?

**Exploratory, existing data, CPU only. Nothing here is a pre-registered test, and no frozen file was changed.** Pairing, strict grading, selection and the *repaired* definition are the master table's: selected = terse samples 1-8 unanimous and wrong; repaired = share of selected items whose cot samples 9-16 are majority-correct, minus the same share for terse samples 9-16 (control); 95% CI = bootstrap over items (programs for code / strings / lists) with the selection re-applied in every draw, 2,000 draws, seed 0, percentile. Terse styles per family as in `paper_analysis.py` (Qwen2.5: direct, CRUXEval default; Llama: direct).

Columns: *terse sample error* = share of valid terse samples that are wrong, over all items of the bin; *UW-selected share* = selected items / items of the bin; † = fewer than 10 selected items (read as anecdote).

### GSM8K: calculation steps in the gold solution

Steps = number of `<<...>>` calculator annotations in the gold solution. Qwen2.5: step counts {'0': 18, '1': 65, '2': 357, '3': 364, '4': 290, '5': 138, '6': 57, '7': 21, '8': 9}; Llama: step counts {'0': 18, '1': 65, '2': 357, '3': 364, '4': 290, '5': 138, '6': 57, '7': 21, '8': 9}

| steps | model | items | terse sample error | UW-selected share | **n selected** | **repaired, pp [95% CI]** |
|---|---|---:|---:|---:|---:|---|
| 1-2 steps | Qwen2.5 | 422 | 56.8% | 22.0% | 93 | +90 [+84, +96] |
| 1-2 steps | Llama | 422 | 76.4% | 11.6% | 49 | +94 [+86, +100] |
| 3-4 steps | Qwen2.5 | 654 | 84.5% | 16.5% | 108 | +87 [+80, +93] |
| 3-4 steps | Llama | 654 | 94.4% | 2.9% | 19 | +84 [+65, +100] |
| 5+ steps | Qwen2.5 | 225 | 92.0% | 4.0% | 9 † | +78 [+50, +100] |
| 5+ steps | Llama | 225 | 96.9% | 0.9% | 2 † | +100 [+100, +100] |

* Qwen2.5: repaired(5+ steps) − repaired(1-2 steps) = -13 pp [-43, +12]  (all bins together: +88 pp [+83, +92], n selected 214)
* Llama: repaired(5+ steps) − repaired(1-2 steps) = +6 pp [+0, +14]  (all bins together: +92 pp [+85, +97], n selected 72)


### CRUXEval: lines of code in the function (tertiles)

Lines = non-empty lines of the function incl. the `def` line. Tertile cut points 5 / 6 are taken over the run's items (same 800 items for both models; line counts range 2-12, median 5); the three bins are not exactly equal in size because of ties.

| lines | model | items | terse sample error | UW-selected share | **n selected** | **repaired, pp [95% CI]** |
|---|---|---:|---:|---:|---:|---|
| T1: <= 5 lines | Qwen2.5 | 421 | 60.1% | 4.3% | 18 | +56 [+33, +77] |
| T1: <= 5 lines | Llama | 421 | 64.7% | 7.8% | 33 | +42 [+26, +59] |
| T2: 6-6 lines | Qwen2.5 | 139 | 63.0% | 2.9% | 4 † | +75 [+0, +100] |
| T2: 6-6 lines | Llama | 139 | 69.7% | 8.6% | 12 | +67 [+37, +92] |
| T3: >= 7 lines | Qwen2.5 | 240 | 69.6% | 4.2% | 10 | +30 [+0, +60] |
| T3: >= 7 lines | Llama | 240 | 73.3% | 5.8% | 14 | +64 [+38, +90] |

* Qwen2.5: repaired(T3) − repaired(T1) = -26 pp [-61, +13]
* Llama: repaired(T3) − repaired(T1) = +22 pp [-10, +52]

### code (arithmetic statement): statement template (canonical form)

11 templates (N = a number, v = a variable). Many bins are small: † marks fewer than 10 selected items. A template with 0 selected items is shown with 0 and no estimate.

| template | model | items | terse sample error | UW-selected share | **n selected** | **repaired, pp [95% CI]** |
|---|---|---:|---:|---:|---:|---|
| (v * N - v) // N | Qwen2.5 | 46 | 87.4% | 39.1% | 18 | +94 [+81, +100] |
| (v * N - v) // N | Llama | 46 | 93.8% | 0.0% | 0 | – |
| v % N + v | Qwen2.5 | 44 | 91.8% | 36.4% | 16 | +75 [+50, +94] |
| v % N + v | Llama | 44 | 91.5% | 0.0% | 0 | – |
| v + v | Qwen2.5 | 43 | 39.5% | 20.9% | 9 † | +100 [+100, +100] |
| v + v | Llama | 43 | 60.3% | 20.9% | 9 † | +100 [+100, +100] |
| (v - v) // N | Qwen2.5 | 39 | 69.6% | 25.6% | 10 | +100 [+100, +100] |
| (v - v) // N | Llama | 39 | 77.1% | 0.0% | 0 | – |
| -v % N - v | Qwen2.5 | 38 | 98.7% | 28.9% | 11 | +73 [+38, +100] |
| -v % N - v | Llama | 38 | 97.9% | 5.3% | 2 † | +0 [+0, +0] |
| v - v | Qwen2.5 | 34 | 59.7% | 32.4% | 11 | +100 [+100, +100] |
| v - v | Llama | 34 | 67.8% | 5.9% | 2 † | +100 [+100, +100] |
| abs(v - v) + v * N | Qwen2.5 | 33 | 98.7% | 3.0% | 1 † | +100 [+100, +100] |
| abs(v - v) + v * N | Llama | 33 | 98.5% | 0.0% | 0 | – |
| (v + v) % N | Qwen2.5 | 32 | 76.8% | 21.9% | 7 † | +43 [+0, +80] |
| (v + v) % N | Llama | 32 | 73.6% | 6.2% | 2 † | +50 [+0, +100] |
| max(v, v) - min(v, v) | Qwen2.5 | 32 | 91.6% | 34.4% | 11 | +100 [+100, +100] |
| max(v, v) - min(v, v) | Llama | 32 | 96.3% | 0.0% | 0 | – |
| v * N | Qwen2.5 | 30 | 0.0% | 0.0% | 0 | – |
| v * N | Llama | 30 | 12.5% | 0.0% | 0 | – |
| v * v - v | Qwen2.5 | 29 | 89.2% | 3.4% | 1 † | +100 [+100, +100] |
| v * v - v | Llama | 29 | 98.5% | 0.0% | 0 | – |

* all templates: Qwen2.5 +87 pp [+80, +94], n selected 95; Llama +80 pp [+57, +100], n selected 15

### strings (string operation): operation family

Families group the generator's statement templates by the operation they exercise (grouping defined in `difficulty_check.py`, fixed before looking at repair).

| family | model | items | terse sample error | UW-selected share | **n selected** | **repaired, pp [95% CI]** |
|---|---|---:|---:|---:|---:|---|
| case | Qwen2.5 | 69 | 40.5% | 14.5% | 10 | +80 [+50, +100] |
| case | Llama | 69 | 44.1% | 8.7% | 6 † | +83 [+60, +100] |
| concat + slice | Qwen2.5 | 17 | 76.5% | 5.9% | 1 † | +0 [+0, +0] |
| concat + slice | Llama | 17 | 84.2% | 11.8% | 2 † | +0 [+0, +0] |
| find / count | Qwen2.5 | 71 | 65.6% | 22.5% | 16 | +62 [+36, +88] |
| find / count | Llama | 71 | 65.6% | 12.7% | 9 † | +56 [+20, +88] |
| replace | Qwen2.5 | 56 | 75.2% | 1.8% | 1 † | +100 [+100, +100] |
| replace | Llama | 56 | 79.4% | 7.1% | 4 † | +75 [+0, +100] |
| slice | Qwen2.5 | 78 | 82.1% | 14.1% | 11 | +64 [+38, +89] |
| slice | Llama | 78 | 87.0% | 3.8% | 3 † | +33 [+0, +100] |
| split / join | Qwen2.5 | 109 | 49.0% | 9.2% | 10 | +60 [+33, +100] |
| split / join | Llama | 109 | 53.9% | 6.4% | 7 † | +43 [+0, +83] |

### strings (string operation): statement template (canonical form)

22 templates (N = a number, S = a string literal, V = s/t/u). Many bins are small: † marks fewer than 10 selected items. A template with 0 selected items is shown with 0 and no estimate.

| template | model | items | terse sample error | UW-selected share | **n selected** | **repaired, pp [95% CI]** |
|---|---|---:|---:|---:|---:|---|
| V.split('S') | Qwen2.5 | 26 | 28.5% | 3.8% | 1 † | +100 [+100, +100] |
| V.split('S') | Llama | 26 | 35.6% | 3.8% | 1 † | +0 [+0, +0] |
| V.replace('S', 'S') | Qwen2.5 | 23 | 61.1% | 4.3% | 1 † | +100 [+100, +100] |
| V.replace('S', 'S') | Llama | 23 | 70.7% | 8.7% | 2 † | +50 [+0, +100] |
| V[N::N] | Qwen2.5 | 22 | 93.2% | 13.6% | 3 † | +67 [+0, +100] |
| V[N::N] | Llama | 22 | 86.9% | 0.0% | 0 | – |
| 'S'.join(V.split('S')) | Qwen2.5 | 21 | 43.4% | 0.0% | 0 | – |
| 'S'.join(V.split('S')) | Llama | 21 | 30.4% | 0.0% | 0 | – |
| w[N] + V[N:N:N] | Qwen2.5 | 21 | 93.2% | 14.3% | 3 † | +67 [+50, +100] |
| w[N] + V[N:N:N] | Llama | 21 | 94.3% | 14.3% | 3 † | +33 [+0, +100] |
| V.find('S', N) | Qwen2.5 | 21 | 67.3% | 23.8% | 5 † | +40 [+0, +100] |
| V.find('S', N) | Llama | 21 | 66.4% | 9.5% | 2 † | +100 [+100, +100] |
| V[N:N:N] | Qwen2.5 | 20 | 88.1% | 5.0% | 1 † | +100 [+100, +100] |
| V[N:N:N] | Llama | 20 | 97.8% | 5.0% | 1 † | +100 [+100, +100] |
| 'S'.join(w) | Qwen2.5 | 20 | 30.7% | 5.0% | 1 † | +100 [+100, +100] |
| 'S'.join(w) | Llama | 20 | 52.4% | 15.0% | 3 † | +67 [+0, +100] |
| V.find('S') | Qwen2.5 | 19 | 72.4% | 21.1% | 4 † | +50 [+0, +100] |
| V.find('S') | Llama | 19 | 86.2% | 10.5% | 2 † | +50 [+0, +100] |
| V[N:N].upper() | Qwen2.5 | 19 | 93.1% | 26.3% | 5 † | +60 [+0, +100] |
| V[N:N].upper() | Llama | 19 | 91.8% | 21.1% | 4 † | +75 [+0, +100] |
| V.lower() | Qwen2.5 | 19 | 0.0% | 0.0% | 0 | – |
| V.lower() | Llama | 19 | 15.1% | 0.0% | 0 | – |
| V[::N].replace('S', 'S') | Qwen2.5 | 19 | 91.1% | 0.0% | 0 | – |
| V[::N].replace('S', 'S') | Llama | 19 | 95.1% | 0.0% | 0 | – |
| V[N:N] | Qwen2.5 | 19 | 57.6% | 21.1% | 4 † | +50 [+0, +100] |
| V[N:N] | Llama | 19 | 76.6% | 10.5% | 2 † | +0 [+0, +0] |
| V.upper() | Qwen2.5 | 18 | 6.2% | 5.6% | 1 † | +100 [+100, +100] |
| V.upper() | Llama | 18 | 11.5% | 0.0% | 0 | – |
| V.count('S') | Qwen2.5 | 18 | 42.0% | 27.8% | 5 † | +80 [+33, +100] |
| V.count('S') | Llama | 18 | 27.8% | 11.1% | 2 † | +50 [+0, +100] |
| 'S'.join(w)[N:N] | Qwen2.5 | 17 | 56.2% | 23.5% | 4 † | +25 [+0, +100] |
| 'S'.join(w)[N:N] | Llama | 17 | 75.6% | 0.0% | 0 | – |
| V + V[N:N] | Qwen2.5 | 17 | 76.5% | 5.9% | 1 † | +0 [+0, +0] |
| V + V[N:N] | Llama | 17 | 84.2% | 11.8% | 2 † | +0 [+0, +0] |
| V[::N] | Qwen2.5 | 17 | 87.9% | 17.6% | 3 † | +67 [+50, +100] |
| V[::N] | Llama | 17 | 86.0% | 0.0% | 0 | – |
| V.replace('S', 'S', N) | Qwen2.5 | 14 | 76.8% | 0.0% | 0 | – |
| V.replace('S', 'S', N) | Llama | 14 | 72.3% | 14.3% | 2 † | +100 [+100, +100] |
| V.upper() + V.lower() | Qwen2.5 | 13 | 70.3% | 30.8% | 4 † | +100 [+100, +100] |
| V.upper() + V.lower() | Llama | 13 | 62.2% | 15.4% | 2 † | +100 [+100, +100] |
| V.rfind('S') | Qwen2.5 | 13 | 85.6% | 15.4% | 2 † | +100 [+100, +100] |
| V.rfind('S') | Llama | 13 | 86.5% | 23.1% | 3 † | +33 [+0, +100] |
| V.split('S')[N] | Qwen2.5 | 4 | 25.0% | 25.0% | 1 † | +100 [+100, +100] |
| V.split('S')[N] | Llama | 4 | 0.0% | 0.0% | 0 | – |

* all templates: Qwen2.5 +65 pp [+51, +78], n selected 49; Llama +55 pp [+36, +72], n selected 31

### lists / dicts (list or dict operation): operation family

Families group the generator's statement templates by the operation they exercise (grouping defined in `difficulty_check.py`, fixed before looking at repair).

| family | model | items | terse sample error | UW-selected share | **n selected** | **repaired, pp [95% CI]** |
|---|---|---:|---:|---:|---:|---|
| aggregate (sum / count / index) | Qwen2.5 | 53 | 40.9% | 18.9% | 10 | +90 [+62, +100] |
| aggregate (sum / count / index) | Llama | 53 | 36.1% | 9.4% | 5 † | +60 [+0, +100] |
| dict | Qwen2.5 | 69 | 19.9% | 1.4% | 1 † | +100 [+100, +100] |
| dict | Llama | 69 | 16.6% | 0.0% | 0 | – |
| mutate (append / insert / pop / extend / reverse) | Qwen2.5 | 119 | 38.8% | 19.3% | 23 | +48 [+28, +70] |
| mutate (append / insert / pop / extend / reverse) | Llama | 119 | 48.5% | 17.6% | 21 | +76 [+57, +93] |
| slice | Qwen2.5 | 58 | 64.9% | 17.2% | 10 | +70 [+38, +100] |
| slice | Llama | 58 | 80.9% | 8.6% | 5 † | +40 [+0, +100] |
| sort (key) | Qwen2.5 | 101 | 91.4% | 18.8% | 19 | +58 [+35, +78] |
| sort (key) | Llama | 101 | 96.1% | 3.0% | 3 † | +33 [+0, +100] |

### lists / dicts (list or dict operation): statement template (canonical form)

22 templates (N = a number, S = a string literal, V = s/t/u). Many bins are small: † marks fewer than 10 selected items. A template with 0 selected items is shown with 0 and no estimate.

| template | model | items | terse sample error | UW-selected share | **n selected** | **repaired, pp [95% CI]** |
|---|---|---:|---:|---:|---:|---|
| xs.insert(N, N) | Qwen2.5 | 26 | 47.8% | 34.6% | 9 † | +56 [+20, +89] |
| xs.insert(N, N) | Llama | 26 | 55.0% | 19.2% | 5 † | +80 [+33, +100] |
| xs.append(N) | Qwen2.5 | 25 | 0.0% | 0.0% | 0 | – |
| xs.append(N) | Llama | 25 | 0.0% | 0.0% | 0 | – |
| ys = xs[::N] | Qwen2.5 | 22 | 82.4% | 27.3% | 6 † | +83 [+50, +100] |
| ys = xs[::N] | Llama | 22 | 84.9% | 4.5% | 1 † | +100 [+100, +100] |
| ys = sorted(xs, key=lambda e: (e % N, -e)) | Qwen2.5 | 21 | 99.4% | 4.8% | 1 † | +0 [+0, +0] |
| ys = sorted(xs, key=lambda e: (e % N, -e)) | Llama | 21 | 99.1% | 4.8% | 1 † | +0 [+0, +0] |
| d.update({'S': N}) | Qwen2.5 | 21 | 0.0% | 0.0% | 0 | – |
| d.update({'S': N}) | Llama | 21 | 0.0% | 0.0% | 0 | – |
| ys = sorted(xs, key=lambda e: -e) | Qwen2.5 | 20 | 75.6% | 25.0% | 5 † | +60 [+0, +100] |
| ys = sorted(xs, key=lambda e: -e) | Llama | 20 | 89.4% | 5.0% | 1 † | +100 [+100, +100] |
| ys = xs[N:N] | Qwen2.5 | 20 | 38.4% | 20.0% | 4 † | +50 [+0, +100] |
| ys = xs[N:N] | Llama | 20 | 68.8% | 15.0% | 3 † | +0 [+0, +0] |
| xs.pop(N) | Qwen2.5 | 19 | 47.0% | 36.8% | 7 † | +29 [+0, +70] |
| xs.pop(N) | Llama | 19 | 55.9% | 31.6% | 6 † | +50 [+0, +100] |
| xs.sort(key=lambda e: abs(e - N)) | Qwen2.5 | 19 | 90.5% | 31.6% | 6 † | +67 [+25, +100] |
| xs.sort(key=lambda e: abs(e - N)) | Llama | 19 | 97.4% | 5.3% | 1 † | +0 [+0, +0] |
| v = sum(xs[N:N]) | Qwen2.5 | 19 | 77.6% | 21.1% | 4 † | +75 [+0, +100] |
| v = sum(xs[N:N]) | Llama | 19 | 72.4% | 5.3% | 1 † | +0 [+0, +0] |
| xs.extend(ys[N:N]) | Qwen2.5 | 18 | 60.4% | 16.7% | 3 † | +67 [+0, +100] |
| xs.extend(ys[N:N]) | Llama | 18 | 83.7% | 33.3% | 6 † | +100 [+100, +100] |
| d.update({'S': N, 'S': N}) | Qwen2.5 | 18 | 6.9% | 5.6% | 1 † | +100 [+100, +100] |
| d.update({'S': N, 'S': N}) | Llama | 18 | 5.6% | 0.0% | 0 | – |
| xs.reverse() | Qwen2.5 | 18 | 57.3% | 11.1% | 2 † | +100 [+100, +100] |
| xs.reverse() | Llama | 18 | 63.2% | 16.7% | 3 † | +67 [+0, +100] |
| v = xs.count(N) | Qwen2.5 | 18 | 21.9% | 16.7% | 3 † | +100 [+100, +100] |
| v = xs.count(N) | Llama | 18 | 13.2% | 11.1% | 2 † | +100 [+100, +100] |
| v = d.get('S', N) | Qwen2.5 | 17 | 0.0% | 0.0% | 0 | – |
| v = d.get('S', N) | Llama | 17 | 0.0% | 0.0% | 0 | – |
| ys = xs[N:N:N] | Qwen2.5 | 16 | 73.8% | 0.0% | 0 | – |
| ys = xs[N:N:N] | Llama | 16 | 90.6% | 6.2% | 1 † | +100 [+100, +100] |
| v = xs.index(N) | Qwen2.5 | 16 | 18.8% | 18.8% | 3 † | +100 [+100, +100] |
| v = xs.index(N) | Llama | 16 | 18.8% | 12.5% | 2 † | +50 [+0, +100] |
| ys = sorted(xs, key=lambda e: e % N) | Qwen2.5 | 15 | 99.6% | 13.3% | 2 † | +100 [+100, +100] |
| ys = sorted(xs, key=lambda e: e % N) | Llama | 15 | 98.3% | 0.0% | 0 | – |
| ys = sorted(xs, key=lambda e: e % N, reverse=True) | Qwen2.5 | 14 | 99.1% | 21.4% | 3 † | +67 [+0, +100] |
| ys = sorted(xs, key=lambda e: e % N, reverse=True) | Llama | 14 | 96.4% | 0.0% | 0 | – |
| v = d.get('S', N) + sum(xs[N:N]) | Qwen2.5 | 13 | 96.2% | 0.0% | 0 | – |
| v = d.get('S', N) + sum(xs[N:N]) | Llama | 13 | 80.2% | 0.0% | 0 | – |
| v = xs.pop(N) | Qwen2.5 | 13 | 27.4% | 15.4% | 2 † | +0 [+0, +0] |
| v = xs.pop(N) | Llama | 13 | 48.6% | 7.7% | 1 † | +100 [+100, +100] |
| ys = sorted(xs, key=lambda e: abs(e - N)) | Qwen2.5 | 12 | 85.9% | 16.7% | 2 † | +0 [+0, +0] |
| ys = sorted(xs, key=lambda e: abs(e - N)) | Llama | 12 | 96.9% | 0.0% | 0 | – |

* all templates: Qwen2.5 +62 pp [+50, +73], n selected 63; Llama +65 pp [+48, +80], n selected 34

