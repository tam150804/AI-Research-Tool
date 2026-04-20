import openai

try:
    from openai.error import OpenAIError
except ImportError:
    OpenAIError = Exception

from utils.prompts import (
    assumptions_and_evidence_prompt,
    compare_companies_prompt,
    executive_summary_prompt,
    hypotheses_prompt,
    workflow_mapping_prompt,
)


def generate_text(prompt: str, model: str = "gpt-3.5-turbo", temperature: float = 0.3) -> str:
    try:
        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a consulting AI assistant. Answer precisely using only the provided source chunks and do not invent facts. "
                        "Include source names when you cite evidence."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
        )
        return response["choices"][0]["message"]["content"].strip()
    except OpenAIError as exc:
        return f"OpenAI API error: {exc}"
    except Exception as exc:
        return f"Unexpected error while generating content: {exc}"


def generate_executive_summary(topic: str, retrieved_chunks: list[dict], model: str = "gpt-3.5-turbo") -> str:
    prompt = executive_summary_prompt(topic, retrieved_chunks)
    return generate_text(prompt, model=model)


def generate_compare_companies(
    company_a: str,
    company_b: str,
    focus: str,
    retrieved_chunks: list[dict],
    model: str = "gpt-3.5-turbo",
) -> str:
    prompt = compare_companies_prompt(company_a, company_b, focus, retrieved_chunks)
    return generate_text(prompt, model=model)


def generate_assumptions_and_evidence(topic: str, retrieved_chunks: list[dict], model: str = "gpt-3.5-turbo") -> str:
    prompt = assumptions_and_evidence_prompt(topic, retrieved_chunks)
    return generate_text(prompt, model=model)


def generate_hypotheses(topic: str, retrieved_chunks: list[dict], model: str = "gpt-3.5-turbo") -> str:
    prompt = hypotheses_prompt(topic, retrieved_chunks)
    return generate_text(prompt, model=model)


def generate_workflow_mapping(process: str, retrieved_chunks: list[dict], model: str = "gpt-3.5-turbo") -> str:
    prompt = workflow_mapping_prompt(process, retrieved_chunks)
    return generate_text(prompt, model=model)
