import json

from src.data import NONE

SYSTEM = (
    "Найди максимальную цену, которую покупатель сам предложил или считает приемлемой, "
    "даже если продавец не согласен. Учитывай бюджет. Для диапазона возьми верхнюю "
    "границу. Не учитывай суммы продавца, отдельные скидки, доставку и доплату при "
    "обмене. Выведи только точную цитату цены без вводных слов и конечного знака вопроса "
    "либо NONE. Сохрани написание, пробелы, валюту и единицы."
)


def prompt(chat, messages):
    dialogue = [
        {"роль": "продавец" if message.seller else "покупатель", "текст": message.text}
        for message in messages
    ]
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": (
            f"Категория: {chat.vertical}\n"
            f"Диалог: {json.dumps(dialogue, ensure_ascii=False)}"
        )},
    ]


def guarded_answer(chat, output, messages=None):
    output = output.strip().removesuffix("?").rstrip()
    if output and output != NONE and any(
        not msg.seller and output in msg.text for msg in (chat.messages if messages is None else messages)
    ):
        return output
    return NONE


def encode_prompt(tokenizer, chat, limit):
    def render(messages):
        rendered = tokenizer.apply_chat_template(
            prompt(chat, messages), tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        return tokenizer.encode(rendered, add_special_tokens=False)

    messages = chat.messages
    tokens = render(messages)
    full_length = len(tokens)
    if full_length <= limit:
        return tokens, messages, full_length
    best = render(())
    if len(best) > limit:
        raise ValueError("Configured context cannot fit the chat template")
    # При усечении сохраняем начало и конец диалога в исходном порядке.
    retained = ()
    lo, hi = 1, len(messages) - 1
    while lo <= hi:
        size = (lo + hi) // 2
        head, tail = (size + 1) // 2, size // 2
        selected = messages[:head] + messages[len(messages) - tail:]
        tokens = render(selected)
        if len(tokens) <= limit:
            best, retained = tokens, selected
            lo = size + 1
        else:
            hi = size - 1
    return best, retained, full_length


def encode_training(tokenizer, chat, max_length, max_new_tokens=None):
    response = tokenizer.encode(chat.target, add_special_tokens=False) + [tokenizer.eos_token_id]
    budget = len(response) if max_new_tokens is None else max_new_tokens
    if len(response) > budget or budget >= max_length:
        return None, "answer_too_long", None
    prefix, retained, full_length = encode_prompt(tokenizer, chat, max_length - budget)
    full_length += len(response)
    if chat.target != NONE and not any(
        not msg.seller and chat.target in msg.text for msg in retained
    ):
        exists = any(not msg.seller and chat.target in msg.text for msg in chat.messages)
        return None, "quote_lost_to_truncation" if exists else "quote_absent_from_buyer", full_length
    return {
        "input_ids": prefix + response,
        "labels": [-100] * len(prefix) + response,
    }, "truncated" if len(retained) < len(chat.messages) else "full", full_length
