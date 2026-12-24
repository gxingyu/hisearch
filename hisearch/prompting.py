def build_initial_messages(
    *,
    query: str,
    system_prompt: str,
    retrieval_instruction: str,
) -> list[dict[str, str]]:
    user_prompt = f"Query: {query}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
