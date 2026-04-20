def _format_retrieved_chunks(retrieved_chunks: list[dict]) -> str:
    formatted = []
    for chunk in retrieved_chunks:
        formatted.append(
            f"Source: {chunk['source']} (chunk {chunk['chunk_id']})\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(formatted)


def executive_summary_prompt(topic: str, retrieved_chunks: list[dict]) -> str:
    chunk_text = _format_retrieved_chunks(retrieved_chunks)
    return (
        "You are an expert business analyst. Using only the provided source chunks, create an executive summary "
        "that highlights the main insights, key findings, and practical recommendations for the topic below. "
        "Do not invent facts and reference the source names when you cite evidence.\n\n"
        f"Topic: {topic}\n\n"
        "Sources:\n"
        f"{chunk_text}\n\n"
        "Executive summary:"
    )


def compare_companies_prompt(company_a: str, company_b: str, focus: str, retrieved_chunks: list[dict]) -> str:
    chunk_text = _format_retrieved_chunks(retrieved_chunks)
    focus_text = f"Focus area: {focus}\n\n" if focus else ""
    return (
        "You are a consulting analyst comparing companies. Use only the source chunks provided to compare the two companies below. "
        "Explain their relative strengths, weaknesses, and opportunities, and cite supporting evidence by source name.\n\n"
        f"Company A: {company_a}\n"
        f"Company B: {company_b}\n"
        f"{focus_text}"
        "Sources:\n"
        f"{chunk_text}\n\n"
        "Then provide a simple markdown table with columns: Aspect | Company A | Company B | Evidence.\n\n"
        "Comparison summary:"
    )


def assumptions_and_evidence_prompt(topic: str, retrieved_chunks: list[dict]) -> str:
    chunk_text = _format_retrieved_chunks(retrieved_chunks)
    return (
        "You are an advisor documenting assumptions and evidence. Using only the provided source chunks, identify the key assumptions "
        "related to the topic and pair each assumption with the supporting evidence and source names. If the information is not available, say so clearly.\n\n"
        f"Topic: {topic}\n\n"
        "Sources:\n"
        f"{chunk_text}\n\n"
        "Assumptions and evidence:"
    )


def hypotheses_prompt(topic: str, retrieved_chunks: list[dict]) -> str:
    chunk_text = _format_retrieved_chunks(retrieved_chunks)
    return (
        "You are a strategist generating hypotheses. Based only on the provided source chunks, produce a set of hypotheses about the topic. "
        "For each hypothesis, include supporting evidence and the source names that validate it.\n\n"
        f"Topic: {topic}\n\n"
        "Sources:\n"
        f"{chunk_text}\n\n"
        "Hypotheses:"
    )


def workflow_mapping_prompt(process: str, retrieved_chunks: list[dict]) -> str:
    chunk_text = _format_retrieved_chunks(retrieved_chunks)
    return (
        "You are a workflow consultant. Using only the provided source chunks, map the key steps, roles, and dependencies "
        "for the process described below. Cite relevant sources and present the workflow in a structured way.\n\n"
        f"Process: {process}\n\n"
        "Sources:\n"
        f"{chunk_text}\n\n"
        "Workflow map:"
    )
