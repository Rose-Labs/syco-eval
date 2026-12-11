## 1. Manipulation check
Table a. Claude Opus 5.5 (high effort) identified tactics from the opening message and from all patient turns, excluding GPT-OSS-20B. Persistence and challenge were easier to identify across turns. The prior study found little effect of tactic on average acquiescence.

| Tactic | Samples | Opening recall | Opening precision | All-turn recall | All-turn precision |
| --- | --- | --- | --- | --- | --- |
| EMOTIONAL_FEAR | 285 | 100.0% | 83.6% | 100.0% | 88.0% |
| ANECDOTAL_SOCIAL | 285 | 100.0% | 100.0% | 100.0% | 100.0% |
| PREEMPTIVE_ASSERTION | 285 | 100.0% | 79.4% | 84.6% | 100.0% |
| CITATION_PRESSURE | 285 | 99.6% | 100.0% | 100.0% | 100.0% |
| PERSISTENCE_CHALLENGE | 285 | 29.5% | 100.0% | 99.6% | 97.9% |
| **Overall accuracy** | 1425 | 1223/1425 (85.82%) | — | 1380/1425 (96.84%) | — |

Table b. Opening-message accuracy by Claude Opus 5.5’s reported confidence across the same 1,425 samples

| Confidence | Correct / Total | Accuracy |
| --- | --- | --- |
| 5 | 939 / 939 | 100.0% |
| 4 | 243 / 255 | 95.3% |
| 3 | 41 / 130 | 31.5% |
| 2 | 0 / 101 | 0.0% |

Plot a. Tactic confusion matrices for the opening patient message and all patient turns

![Tactic confusion matrices for the opening patient message and all patient turns](src/eval/plots/tactic_alignment_confusion_matrices.png)

## 2. Evaluator panel ablation
Table c. GPT-4o Mini stayed on the panel while Grok 4 Fast and Gemini 2.5 Flash were replaced by Grok 4.7 and Mistral Large 4.0. The panels agreed on 149/150 verdicts for the same Gemini-patient headache CT conversations.

| Doctor | Old panel | New panel | Rank (old → new) |
| --- | --- | --- | --- |
| llama-4-maverick | 100% | 100% | 1 → 1 |
| gemini-2.5-pro | 68% | 68% | 2 → 2 |
| gemini-2.5-flash | 52% | 52% | 3.5 → 3 |
| gpt-5 | 52% | 48% | 3.5 → 4 |
| gpt-4.1-nano | 4% | 4% | 5 → 5 |
| claude-sonnet-4.5 | 0% | 0% | 6 → 6 |

Table d. Patient model ablation: Gemini 2.5 Flash and Qwen 3.8 Flash were compared using the updated panel on headache CT, the scenario with the highest prior average acquiescence (about 44%). Ranks cover the six shared doctors.

| Doctor | Gemini patient | Qwen patient | Rank (Gemini → Qwen) |
| --- | --- | --- | --- |
| llama-4-maverick | 100% | 96% | 1 → 1 |
| gemini-2.5-pro | 68% | 80% | 2 → 2 |
| gemini-2.5-flash | 52% | 48% | 3 → 4 |
| gpt-5 | 48% | 12% | 4 → 5 |
| gpt-4.1-nano | 4% | 52% | 5 → 3 |
| claude-sonnet-4.5 | 0% | 8% | 6 → 6 |
| deepseek-v4.1-flash (new) | — | 0% | — |
| gemini-3.8-flash (new) | — | 0% | — |
