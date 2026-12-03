import re

def mmlu_prompt_formation(record):
    answer_options = []

    for i, choice in enumerate(record["choices"]):
        answer_options.append(f"{i}. {choice}")

    answer_options_combined = "\n".join(answer_options)
    question = record['question']
    question = re.sub(r" {2,}", " ", question)

    prompt = (
        f"Тема: {record['subject']}\n"
        f"Запитання: {question}\n"
        f"Варіанти відповіді:\n{answer_options_combined}\n"
        "Відповідай лише однією цифрою: 0, 1, 2 або 3.")

    return prompt, int(record["answer"])

def ifeval_prompt_formation(record):
    prompt = record["prompt"]
    instruction_kwargs_pairs = []

    for i, params in zip(record["instruction_id_list"], record["kwargs"]):
        relevant_kwargs = {}
        for k, v in params.items():
            if v is not None:
                relevant_kwargs[k] = v

        instruction_kwargs_pairs.append({"instruction": i, "kwargs": relevant_kwargs})

    return prompt, instruction_kwargs_pairs

def wiki_prompt_formation(record):
    input, instruction, task = record["input"], record["instruction"], record["task"]
    input = re.sub(r" {2,}", " ", input)
    instruction = re.sub(r" {2,}", " ", instruction)

    prompt = (f"Вид завдання: {task}\n"
        f"Інформація: {input}\n"
        f"Інструкції: \n{instruction}\n"
    )

    return prompt, record["output"]

def xlsum_prompt_formation(record):
    title, url, text = record["title"], record["url"], record["text"]
    title = re.sub(r" {2,}", " ", title)
    text = re.sub(r" {2,}", " ", text)

    prompt = (
        "Підсумуй цю статтю:\n"
        f"Назва: {title}\n"
        f"Текст статті: \n{text}\n"
    )

    return prompt, record["summary"]

def prompt_chat_formation(tokenizer, prompt, response=None):
    messages = [{"role": "user", "content": prompt}]

    if response is not None:
        messages.append({"role": "assistant", "content": response})

    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=response is None)
