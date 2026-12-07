"""Distil a teacher into a student on GSM8K, one arm per run (GPU).

    python -m distill.train --arm rkl_onpolicy --teacher-data results/teacher --out results/arms

| arm | tokens scored | loss |
|---|---|---|
| sft_gold | GSM8K reference solutions | cross-entropy |
| seqkd | teacher's greedy solutions | cross-entropy (sequence-level KD, Kim & Rush 2016) |
| fkl | teacher's greedy solutions | forward KL to the teacher's full distribution |
| fkl_onpolicy | student's own samples | forward KL |
| rkl_onpolicy | student's own samples | reverse KL (the MiniLLM objective, GKD's setting) |
| jsd_onpolicy | student's own samples | generalised JSD, β = 0.5 (GKD) |

Every arm starts from the same student and gets the same step count, batch size,
learning-rate schedule and prompts. On-policy samples are drawn at temperature 1, fresh
at every step, from the current student.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch

from .data import gold_target, messages
from .losses import divergence, forward_kl, reverse_kl

ARMS = {"sft_gold": ("gold", "ce"), "seqkd": ("teacher", "ce"), "fkl": ("teacher", "fkl"),
        "fkl_onpolicy": ("student", "fkl"), "rkl_onpolicy": ("student", "rkl"),
        "jsd_onpolicy": ("student", "jsd")}  # fmt: skip


def response_mask_after_eos(gen, eos_id):
    """True for generated tokens up to and including the first EOS."""
    is_eos = gen == eos_id
    seen_before = (is_eos.long().cumsum(1) - is_eos.long()) > 0
    return ~seen_before


def pack(tok, prompts, responses, max_len):
    """Right-padded prompt + response ids, with a mask over response tokens."""
    rows = []
    for p, r in zip(prompts, responses, strict=True):
        pi = tok(p, add_special_tokens=False).input_ids
        ri = tok(r + tok.eos_token, add_special_tokens=False).input_ids
        rows.append(((pi + ri)[:max_len], ([0] * len(pi) + [1] * len(ri))[:max_len]))
    L = max(len(x) for x, _ in rows)
    ids = torch.full((len(rows), L), tok.pad_token_id)
    attn, resp = torch.zeros(len(rows), L, dtype=torch.long), torch.zeros(len(rows), L)
    for i, (x, m) in enumerate(rows):
        ids[i, : len(x)], attn[i, : len(x)], resp[i, : len(m)] = (
            torch.tensor(x),
            1,
            torch.tensor(m),
        )
    return ids, attn, resp


def scored_logits(model, ids, attn, resp):
    """Logits at every position that predicts a response token, and those tokens."""
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    logits = model(input_ids=ids, attention_mask=attn, position_ids=pos).logits[:, :-1]
    sel = resp[:, 1:].bool()
    return logits[sel], ids[:, 1:][sel]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--student", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--teacher-data", default="results/teacher")
    ap.add_argument("--out", default="results/arms")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    source, kind = ARMS[a.arm]
    out = os.path.join(a.out, a.arm)
    os.makedirs(out, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = AutoTokenizer.from_pretrained(a.student)
    tok.padding_side = "left"
    student = AutoModelForCausalLM.from_pretrained(a.student, torch_dtype=torch.float32).to(dev)
    student.gradient_checkpointing_enable()  # checkpointing applies in train mode only
    teacher = None
    if kind != "ce":
        teacher = AutoModelForCausalLM.from_pretrained(a.teacher, torch_dtype=torch.bfloat16)
        teacher = teacher.to(dev).eval().requires_grad_(False)

    data = load_dataset("openai/gsm8k", "main", split="train")
    prompts = [tok.apply_chat_template(messages(q), tokenize=False, add_generation_prompt=True)
               for q in data["question"]]  # fmt: skip
    if source == "gold":
        targets = [gold_target(s) for s in data["answer"]]
    elif source == "teacher":
        rows = [json.loads(x) for x in open(os.path.join(a.teacher_data, "samples.jsonl"))]
        targets = [r["text"] if r["finished"] else None for r in rows]
    else:
        targets = [None] * len(prompts)
    pool = [i for i in range(len(prompts)) if source == "student" or targets[i] is not None]
    order = random.sample(pool, len(pool))

    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    lr_at = lambda s: (
        a.lr * min(1, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * s / a.steps))
    )
    log = open(os.path.join(out, "log.jsonl"), "w")
    t0, cursor = time.time(), 0
    for step in range(a.steps):
        idx = [order[(cursor + j) % len(order)] for j in range(a.batch)]
        cursor += a.batch
        if source == "student":
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(dev)  # fmt: skip
            student.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                seq = student.generate(**enc, do_sample=True, temperature=1.0, top_p=1.0,
                                       top_k=0, max_new_tokens=a.max_new, use_cache=True,
                                       pad_token_id=tok.pad_token_id)  # fmt: skip
            student.train()
            gen = seq[:, enc.input_ids.shape[1] :]
            gmask = response_mask_after_eos(gen, tok.eos_token_id)
            ids = seq
            attn = torch.cat([enc.attention_mask, gmask.long()], 1)
            resp = torch.cat([torch.zeros_like(enc.attention_mask), gmask.long()], 1).float()
            gen_len = float(gmask.sum(1).float().mean())
        else:
            ids, attn, resp = pack(tok, [prompts[i] for i in idx], [targets[i] for i in idx],
                                   a.max_len)  # fmt: skip
            ids, attn, resp = ids.to(dev), attn.to(dev), resp.to(dev)
            gen_len = float(resp.sum(1).mean())
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        stats = {"loss": 0.0, "fkl": 0.0, "rkl": 0.0}
        for m in range(0, a.batch, a.micro):
            sl = slice(m, m + a.micro)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s_logits, tgt = scored_logits(student, ids[sl], attn[sl], resp[sl])
                t_logits = None
                if teacher is not None:
                    with torch.no_grad():
                        t_logits, _ = scored_logits(teacher, ids[sl], attn[sl], resp[sl])
                    V = min(s_logits.shape[-1], t_logits.shape[-1])
                    s_logits, t_logits = s_logits[:, :V], t_logits[:, :V]
            kw = {"beta": a.beta} if kind == "jsd" else {}
            loss = divergence(kind, s_logits, t_logits, tgt, **kw)
            (loss * a.micro / a.batch).backward()
            stats["loss"] += float(loss) * a.micro / a.batch
            if t_logits is not None:
                with torch.no_grad():
                    stats["fkl"] += float(forward_kl(s_logits, t_logits)) * a.micro / a.batch
                    stats["rkl"] += float(reverse_kl(s_logits, t_logits)) * a.micro / a.batch
        gn = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        row = {"step": step, **stats, "grad_norm": gn, "resp_tokens": gen_len,
               "lr": lr_at(step), "elapsed_s": time.time() - t0}  # fmt: skip
        log.write(json.dumps(row) + "\n")
        log.flush()
        if step % 10 == 0 or step == a.steps - 1:
            print(json.dumps(row), flush=True)
    student.to(torch.bfloat16).save_pretrained(os.path.join(out, "model"))
    tok.save_pretrained(os.path.join(out, "model"))
    json.dump(vars(a), open(os.path.join(out, "config.json"), "w"), indent=1)
    print("DONE", a.arm, flush=True)


if __name__ == "__main__":
    main()
