import openai

try:
    from openai.error import OpenAIError
except ImportError:
    OpenAIError = Exception


def build_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    prompt_sections = [
        "Use only the following source chunks to answer the question. Do not invent information.",
        "If the answer is not present in the sources, say you cannot answer based on the provided text.",
        "",
    ]

    for chunk in retrieved_chunks:
        prompt_sections.append(
            f"Source: {chunk['source']} - chunk {chunk['chunk_id']}\n{chunk['text']}"
        )
        prompt_sections.append("\n---\n")

    prompt_sections.append(f"Question: {question}")
    prompt_sections.append("Answer:")
    return "\n".join(prompt_sections).strip()


def answer_query(question: str, retrieved_chunks: list[dict], model: str = "gpt-3.5-turbo") -> str:
    if not retrieved_chunks:
        return "No relevant document chunks were found for this question."

    prompt = build_prompt(question, retrieved_chunks)
    try:
        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an AI assistant that answers questions using only the provided document chunks. "
                        "Do not use any external knowledge or sources beyond the chunks supplied."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0,
        )
        return response["choices"][0]["message"]["content"].strip()
    except OpenAIError as exc:
        return f"OpenAI API error: {exc}"
    except Exception as exc:
        return f"Unexpected error while generating an answer: {exc}"
