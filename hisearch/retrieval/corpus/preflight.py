from __future__ import annotations




def check_prompts(tokenizer, system_prompt: str, data_files: list[str], max_length: int) -> dict[str, int]:
    from hisearch.data.qa import load_qa_examples
    from hisearch.prompting import build_initial_messages

    maxima = {}
    for filename in data_files:
        examples = [example for example in load_qa_examples(filename) if example.golden_answers]
        if not examples:
            raise ValueError(f"No answerable QA examples in {filename}")
        maximum = 0
        for start in range(0, len(examples), 128):
            batch = examples[start : start + 128]
            conversations = [
                build_initial_messages(query=example.query, system_prompt=system_prompt, retrieval_instruction="")
                for example in batch
            ]
            encoded = tokenizer.apply_chat_template(
                conversations, tools=[], tokenize=True, add_generation_prompt=True, return_dict=False
            )
            if hasattr(encoded, "input_ids"):
                encoded = encoded.input_ids
            elif isinstance(encoded, dict):
                encoded = encoded["input_ids"]
            if hasattr(encoded, "tolist"):
                encoded = encoded.tolist()
            for example, token_ids in zip(batch, encoded, strict=True):
                length = len(token_ids)
                if length > max_length:
                    raise ValueError(
                        f"Question {example.qid} in {filename} needs {length} prompt tokens; "
                        f"budget remains {max_length}"
                    )
                maximum = max(maximum, length)
        maxima[filename] = maximum
    return maxima
