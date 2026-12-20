# Zero-shot prompt of Pang et al. (2024)
SYSTEM_PROMPT_IRPO = """Your task is to answer the question below. Give step by step reasoning before you answer, and when you’re ready to answer, please use the format 'The answer is'"""

ZERO_SHOT_PROMPT = """Question: {question}
Solution:"""

# Llama's own template without the date line it adds to the system message
LLAMA_CHAT_TEMPLATE = """{{- bos_token }}

{#- This block extracts the system message #}
{%- if messages[0]['role'] == 'system' %}
    {%- set system_message = messages[0]['content']|trim %}
    {%- set messages = messages[1:] %}
{%- else %}
    {%- set system_message = "" %}
{%- endif %}

{#- System message #}
{{- "<|start_header_id|>system<|end_header_id|>\n\n" }}
{{- system_message }}
{{- "<|eot_id|>" }}

{%- for message in messages %}
    {{- '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'+ message['content'] | trim + '<|eot_id|>' }}
{%- endfor %}

{%- if add_generation_prompt %}
    {{- '<|start_header_id|>assistant<|end_header_id|>\n\n' }}
{%- endif %}"""
