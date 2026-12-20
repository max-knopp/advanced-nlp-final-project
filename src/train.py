"""Fine-tunes a model on the paths chosen by one selection rule."""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from data import load_samples, usable_paths
from selection_rules import MULTI_PATH, SINGLE_PATH, select

IGNORE_INDEX = -100


def tokenize(path, tokenizer):
    """Raw question + path without a chat template; the loss covers the path only."""
    encode = lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]
    question = (tokenizer.bos_token or "") + path["input"]
    input_ids = encode(f"{question} {path['rationale']}{tokenizer.eos_token}")
    n = len(encode(question))
    return {"input_ids": input_ids, "labels": [IGNORE_INDEX] * n + input_ids[n:]}


def collate(batch, pad_token_id):
    pad = lambda key, value: torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(x[key]) for x in batch], batch_first=True, padding_value=value)
    input_ids = pad("input_ids", pad_token_id)
    return {"input_ids": input_ids, "labels": pad("labels", IGNORE_INDEX),
            "attention_mask": input_ids.ne(pad_token_id)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--pool_dir", required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--rule", required=True, choices=SINGLE_PATH + MULTI_PATH)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    set_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, device_map="auto", torch_dtype=torch.bfloat16, use_cache=False)
    if not tokenizer.pad_token_id:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        model.generation_config.pad_token_id = tokenizer.pad_token_id

    selected = select(*usable_paths(load_samples(args.pool_dir), args.budget), args.rule)
    examples = [tokenize(path, tokenizer) for paths in selected.values() for path in paths]
    print(f"{args.rule}: {len(examples)} paths for {len(selected)} problems")

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            args.out_dir, num_train_epochs=1, learning_rate=1e-5, lr_scheduler_type="constant",
            per_device_train_batch_size=2, gradient_accumulation_steps=8, gradient_checkpointing=True,
            bf16=True, seed=0, logging_steps=16, save_strategy="no", report_to="none", remove_unused_columns=False),
        train_dataset=examples,
        processing_class=tokenizer,
        data_collator=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    trainer.train()
    trainer.save_model()
