"""vLLM generation on GSM8K (GPU): teacher data for off-policy arms, and greedy evaluation.

python -m distill.generate teacher --model Qwen/Qwen2.5-3B-Instruct --out results/teacher
python -m distill.generate eval --model results/arms/fkl/model --out results/arms/fkl
"""

from __future__ import annotations

import argparse
import json
import os

from .answers import extract, gold_answer
from .data import messages


def _llm(model):
    from vllm import LLM

    return LLM(model, dtype="bfloat16", max_model_len=1024, gpu_memory_utilization=0.85, seed=0)


def _prompts(llm, questions):
    tok = llm.get_tokenizer()
    return [tok.apply_chat_template(messages(q), tokenize=False, add_generation_prompt=True)
            for q in questions]  # fmt: skip


def run(mode, model, out, max_tokens=512, limit=0):
    from datasets import load_dataset
    from vllm import SamplingParams

    os.makedirs(out, exist_ok=True)
    split = "train" if mode == "teacher" else "test"
    data = load_dataset("openai/gsm8k", "main", split=split)
    if limit:
        data = data.select(range(limit))
    llm = _llm(model)
    outs = llm.generate(_prompts(llm, data["question"]),
                        SamplingParams(temperature=0.0, max_tokens=max_tokens))  # fmt: skip
    rows = []
    for i, (ex, o) in enumerate(zip(data, outs, strict=True)):
        c = o.outputs[0]
        gold = gold_answer(ex["answer"])
        rows.append({"id": i, "text": c.text, "tokens": len(c.token_ids),
                     "finished": c.finish_reason == "stop", "pred": extract(c.text),
                     "gold": gold, "correct": extract(c.text) == gold})  # fmt: skip
    name = "samples.jsonl" if mode == "teacher" else "eval_samples.jsonl"
    with open(os.path.join(out, name), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    n = len(rows)
    summary = {"model": model, "split": split, "n": n,
               "accuracy": sum(r["correct"] for r in rows) / n,
               "finished": sum(r["finished"] for r in rows) / n,
               "boxed": sum("\\boxed" in r["text"] for r in rows) / n,
               "mean_tokens": sum(r["tokens"] for r in rows) / n}  # fmt: skip
    json.dump(summary, open(os.path.join(out, f"{mode}.json"), "w"), indent=1)
    print(json.dumps(summary), flush=True)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["teacher", "eval"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    run(a.mode, a.model, a.out, a.max_tokens, a.limit)


if __name__ == "__main__":
    main()
