Comparison: same method, different execution.
Method hash: A `a91bc1c76ebd6610bf99231081ec65c9d7fdcb4fcd8b4dc2b4a86d5b6860bcb6`; B `a91bc1c76ebd6610bf99231081ec65c9d7fdcb4fcd8b4dc2b4a86d5b6860bcb6`.

| | A: android-sm-m346b-random200 | B: laptop-x86 |
| --- | --- | --- |
| WER (whisper-en-v1, 200 paired files) | 6.84% | 6.80% |
| Substitutions | 216 | 215 |
| Deletions | 24 | 23 |
| Insertions | 47 | 47 |
| Files repeating a phrase of 6+ words | 0 | 0 |
| Files with a stock hallucination line | 0 | 0 |
| Warm-batch pipeline (4 vs 4 threads) | 765.586 s | 145.085 s |
| Warm-batch RTF | 0.502 | 0.095 |

B - A = -0.05 points; 95% paired-bootstrap interval [-0.12, +0.00], p = 0.282 (10000 resamples): no difference shown (interval contains 0).
Files where B made more errors: 0; fewer: 2.
Largest decreases in B: 2830-3980-0036 (-1), 7127-75947-0027 (-1)
