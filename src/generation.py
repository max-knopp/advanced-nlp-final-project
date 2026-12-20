from prompts import LLAMA_CHAT_TEMPLATE, SYSTEM_PROMPT_IRPO, ZERO_SHOT_PROMPT


def chat_prompt(question, tokenizer):
    messages = [{"role": "system", "content": SYSTEM_PROMPT_IRPO},
                {"role": "user", "content": ZERO_SHOT_PROMPT.format(question=question)}]
    # Llama is the only one of our models with a BOS token; vLLM adds it, so it is removed here.
    bos = tokenizer.bos_token
    template = {"chat_template": LLAMA_CHAT_TEMPLATE} if bos else {}
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **template)
    return prompt.removeprefix(bos) if bos else prompt


def generate(model_path, prompts, max_tokens, sample, seed=0):
    """Returns (text, token_ids) per prompt. max_tokens: one limit for all prompts or a list."""
    from vllm import LLM, SamplingParams

    # Llama's default context of 131k tokens does not fit on a 24 GB GPU.
    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=4096, enable_prefix_caching=True, seed=seed)
    decoding = dict(temperature=0.7, top_k=40, top_p=0.95) if sample else dict(temperature=0.0)
    if isinstance(max_tokens, int):
        params = SamplingParams(max_tokens=max_tokens, **decoding)
    else:
        params = [SamplingParams(max_tokens=m, **decoding) for m in max_tokens]
    return [(o.outputs[0].text, o.outputs[0].token_ids) for o in llm.generate(prompts, params)]
