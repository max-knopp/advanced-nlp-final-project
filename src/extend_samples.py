"""Builds the 2,048-token pool by continuing the samples that hit the 1,024-token limit (one shard).
Samples that ended earlier would be the same under a larger limit and are copied."""
import argparse

from transformers import AutoTokenizer

from data import read_jsonl, write_jsonl
from generation import generate
from math_parser import extract_answers

OLD_BUDGET, NEW_BUDGET = 1024, 2048

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--in_file", required=True)
    parser.add_argument("--out_file", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    encode = lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []

    samples = read_jsonl(args.in_file)
    truncated = [s for s in samples if s["token_count"] >= OLD_BUDGET - 1]
    paths = [encode(s["rationale"]) for s in truncated]
    print(f"{len(truncated)} truncated samples; "
          f"{sum(len(p) == OLD_BUDGET for p in paths)} re-tokenise to exactly {OLD_BUDGET} tokens")

    prompts = [{"prompt_token_ids": bos + encode(s["prompt"]) + p} for s, p in zip(truncated, paths)]
    budgets = [max(1, NEW_BUDGET - len(p)) for p in paths]
    outputs = generate(args.model_path, prompts, budgets, sample=True, seed=args.seed)
    for s, path, (text, token_ids) in zip(truncated, paths, outputs):
        s["rationale"] += text
        s["answer"] = str(extract_answers(s["input"], s["rationale"], args.model_name))
        s["token_count"] = len(path) + len(token_ids) - 1
    print(f"{sum(len(t) >= b for (_, t), b in zip(outputs, budgets))} still hit {NEW_BUDGET} tokens")
    write_jsonl(samples, args.out_file)
