| | A: mac-cpu | B: mac-cpu |
| --- | --- | --- |
| WER (whisper-en-v1, 2620 paired files) | 8.82% | 7.19% |
| Substitutions | 3377 | 2809 |
| Deletions | 442 | 381 |
| Insertions | 860 | 624 |
| Files repeating a phrase of 6+ words | 0 | 0 |
| Files with a stock hallucination line | 1 | 0 |
| Mean RTF (1 worker) | 0.164 | 0.075 |
| Mean inference-only RTF | 0.163 | 0.074 |

B - A = -1.63 points; 95% paired-bootstrap interval [-1.84, -1.43], p = 0.000 (10000 resamples): B is better.
Files where B made more errors: 147; fewer: 495.
Largest increases in B: 7176-92135-0023 (+4), 5639-40744-0013 (+4), 8555-284447-0004 (+3), 8230-279154-0010 (+3), 7729-102255-0039 (+3), 7729-102255-0003 (+3), 7176-92135-0043 (+3), 7127-75947-0026 (+3), 672-122797-0061 (+3), 672-122797-0010 (+3)
Largest decreases in B: 4970-29093-0011 (-14), 2961-961-0014 (-8), 3575-170457-0043 (-8), 4446-2271-0014 (-8), 7729-102255-0008 (-8), 3575-170457-0017 (-7), 121-123852-0002 (-6), 2094-142345-0015 (-6), 3575-170457-0036 (-6), 4507-16021-0039 (-6)
