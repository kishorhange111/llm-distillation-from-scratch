"""GSM8K prompts and targets."""

from __future__ import annotations

import re

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."


def messages(question):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]


def gold_target(solution: str) -> str:
    """A GSM8K reference solution in the same answer format the models are asked for.

    Calculator annotations such as <<48/2=24>> are removed, and the final '#### 72'
    becomes a boxed answer."""
    body, _, ans = solution.partition("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f"{body}\nThe answer is \\boxed{{{ans.strip().replace(',', '')}}}."
