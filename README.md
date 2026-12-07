# llm-distillation-from-scratch

Knowledge distillation for LLMs from scratch: forward and reverse KL, generalised JSD and skew KL, off-policy and on-policy (GKD). Qwen2.5-3B-Instruct is distilled into Qwen2.5-0.5B-Instruct on GSM8K.

## Results

Qwen2.5-3B-Instruct is distilled into Qwen2.5-0.5B-Instruct on the GSM8K training
questions. Every arm uses 300 steps, 16 sequences per step, learning rate 1e-5 with
cosine decay, and seed 0. Scoring is greedy decoding on all 1,319 test problems, and an
answer counts when its final number matches. *Finished* is the share of answers that
end before the 384-token limit. The run used one L4 on Colab. Configs, training logs
and scores are in [`results/qwen3b-to-0.5b/`](results/qwen3b-to-0.5b).

| model | training signal | GSM8K accuracy | finished | mean tokens | train time |
|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct (teacher) | — | **85.3%** | 96% | 316 | — |
| Qwen2.5-0.5B-Instruct (student, before) | — | **49.9%** | 96% | 307 | — |
| `sft_gold` | CE on GSM8K reference solutions | **35.3%** | 98% | 100 | 7 min |
| `seqkd` | CE on teacher's greedy solutions | **49.2%** | 95% | 315 | 9 min |
| `fkl` | forward KL, teacher's solutions | **50.7%** | 95% | 314 | 19 min |
| `rkl_onpolicy` | reverse KL, student's own samples | **53.6%** | 93% | 325 | 93 min |

**What this shows**

- **On-policy reverse KL is the only arm that clearly improves the student**: +3.7 points
  (49.9 → 53.6%). With 1,319 problems the standard error is about 1.4 points, so this is
  about 2.6 SE. It also costs the most: about 93 minutes, against 19 for off-policy KL,
  because the student generates a fresh batch of samples at every step.
- **Off-policy distillation stays at the starting point.** Fine-tuning on the teacher's
  solutions (49.2%), or matching its full token distributions on them (50.7%), stays within
  one standard error of the base model. The student already imitates text like this well.
  What it lacks is recovery from its *own* mistakes, which only on-policy samples expose.
- **Fine-tuning on the gold solutions hurts** (35.3%). GSM8K's reference solutions are terse. After
  training on them, the student answers in 100 tokens on average, against about 310
  before, so it drops the step-by-step reasoning it relied on.
- The gap to the teacher (85.3%) is still large: distillation transfers some of the 3B
  model's skill, not all of it, at 300 steps.

The `fkl_onpolicy` and `jsd_onpolicy` arms are implemented and tested, but they were not
run to completion within the GPU budget, so they are not reported. This is a single seed.
