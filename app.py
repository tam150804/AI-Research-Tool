import io
import os
import re
from typing import List

import pandas as pd
import openai
import streamlit as st
from dotenv import load_dotenv

from utils.chunking import split_text
from utils.file_parser import extract_text
from utils.generators import (
    generate_assumptions_and_evidence,
    generate_compare_companies,
    generate_executive_summary,
    generate_hypotheses,
    generate_workflow_mapping,
)
from utils.qa import answer_query
from utils.reporting import build_markdown_report
from utils.vectorstore import build_vector_index, create_embeddings, search_index

load_dotenv()

openai.api_key = os.getenv("OPENAI_API_KEY")

EMBEDDING_MODEL = "text-embedding-3-large"
CHAT_MODEL = "gpt-3.5-turbo"

st.set_page_config(page_title="AI Research Assistant", layout="wide")
st.title("AI Research Assistant")
st.write(
    "Upload PDF or TXT files, index document chunks with OpenAI embeddings, ask questions, "
    "and generate polished consulting outputs grounded in evidence."
)

if not openai.api_key:
    st.error("Missing OPENAI_API_KEY. Copy `.env.example` to `.env` and add your key.")
    st.stop()

if "documents" not in st.session_state:
    st.session_state["documents"] = []
if "vector_index" not in st.session_state:
    st.session_state["vector_index"] = None
if "query" not in st.session_state:
    st.session_state["query"] = ""
if "answer" not in st.session_state:
    st.session_state["answer"] = ""
if "retrieved_chunks" not in st.session_state:
    st.session_state["retrieved_chunks"] = []
if "executive_output" not in st.session_state:
    st.session_state["executive_output"] = ""
if "executive_chunks" not in st.session_state:
    st.session_state["executive_chunks"] = []
if "compare_output" not in st.session_state:
    st.session_state["compare_output"] = ""
if "compare_chunks" not in st.session_state:
    st.session_state["compare_chunks"] = []
if "assumptions_output" not in st.session_state:
    st.session_state["assumptions_output"] = ""
if "assumptions_chunks" not in st.session_state:
    st.session_state["assumptions_chunks"] = []
if "hypotheses_output" not in st.session_state:
    st.session_state["hypotheses_output"] = ""
if "hypotheses_chunks" not in st.session_state:
    st.session_state["hypotheses_chunks"] = []
if "workflow_output" not in st.session_state:
    st.session_state["workflow_output"] = ""
if "workflow_chunks" not in st.session_state:
    st.session_state["workflow_chunks"] = []
if "index_summary" not in st.session_state:
    st.session_state["index_summary"] = {}
if "processed_signature" not in st.session_state:
    st.session_state["processed_signature"] = None
if "status_message" not in st.session_state:
    st.session_state["status_message"] = "Ready"


def get_file_signature(uploaded_files) -> tuple:
    return tuple(sorted((file.name, getattr(file, "size", None)) for file in uploaded_files))


def reset_index() -> None:
    st.session_state["documents"] = []
    st.session_state["vector_index"] = None
    st.session_state["query"] = ""
    st.session_state["answer"] = ""
    st.session_state["retrieved_chunks"] = []
    st.session_state["executive_output"] = ""
    st.session_state["executive_chunks"] = []
    st.session_state["compare_output"] = ""
    st.session_state["compare_chunks"] = []
    st.session_state["assumptions_output"] = ""
    st.session_state["assumptions_chunks"] = []
    st.session_state["hypotheses_output"] = ""
    st.session_state["hypotheses_chunks"] = []
    st.session_state["workflow_output"] = ""
    st.session_state["workflow_chunks"] = []
    st.session_state["index_summary"] = {}
    st.session_state["processed_signature"] = None
    st.session_state["status_message"] = "Ready"


def retrieve_relevant_chunks(query: str, top_k: int) -> List[dict]:
    if st.session_state["vector_index"] is None:
        return []

    embeddings = create_embeddings([query], model=EMBEDDING_MODEL)
    if not embeddings:
        return []

    query_embedding = embeddings[0]
    search_results = search_index(st.session_state["vector_index"], query_embedding, top_k=top_k)
    return [
        {
            **st.session_state["documents"][item["index"]],
            "score": item["score"],
        }
        for item in search_results
    ]


def display_supporting_chunks(chunks: List[dict]) -> None:
    if not chunks:
        return

    st.markdown("### Supporting chunks")
    for idx, chunk in enumerate(chunks, start=1):
        with st.expander(f"Chunk {idx}: {chunk['source']} (score {chunk['score']:.3f})"):
            st.markdown(f"**Source:** {chunk['source']}  ")
            st.markdown(f"**Chunk ID:** {chunk['chunk_id']}  ")
            st.write(chunk["text"])


def parse_markdown_table(text: str):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    table_lines = []
    in_table = False

    for line in lines:
        if "|" in line:
            table_lines.append(line)
            in_table = True
        elif in_table:
            break

    if len(table_lines) < 2:
        return None

    cleaned = []
    for line in table_lines:
        line = line.strip()
        if line.startswith("|"):
            line = line[1:]
        if line.endswith("|"):
            line = line[:-1]
        cells = [cell.strip() for cell in line.split("|")]
        cleaned.append("|".join(cells))

    csv_text = "\n".join(cleaned)
    try:
        return pd.read_csv(io.StringIO(csv_text), sep="|")
    except Exception:
        return None


def download_report(title: str, query: str, output: str, chunks: List[dict], filename: str) -> None:
    report_content = build_markdown_report(title=title, query=query, output=output, retrieved_chunks=chunks)
    st.download_button(
        f"Download {title}",
        report_content,
        file_name=filename,
        mime="text/markdown",
    )


with st.sidebar:
    st.header("API & status")
    if openai.api_key:
        st.success("OpenAI key loaded")
    else:
        st.error("OpenAI key missing")
        st.write("Copy `.env.example` to `.env` and add your key.")

    st.markdown("### Document processing status")
    if st.session_state["vector_index"] is None:
        st.info("No indexed documents yet.")
    else:
        st.write(f"**Files:** {st.session_state['index_summary'].get('file_count', 0)}")
        st.write(f"**Chunks:** {st.session_state['index_summary'].get('chunk_count', 0)}")
        st.write(f"**Sources:** {len(st.session_state['index_summary'].get('sources', []))}")
        st.write(f"**Total characters:** {st.session_state['index_summary'].get('total_characters', 0)}")

    st.divider()
    st.header("Document ingestion")
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    chunk_size = st.slider(
        "Chunk size",
        min_value=200,
        max_value=2000,
        value=1000,
        step=100,
        help="Maximum characters per chunk before overlap.",
    )
    chunk_overlap = st.slider(
        "Chunk overlap",
        min_value=0,
        max_value=500,
        value=200,
        step=50,
        help="Number of characters that overlap between consecutive chunks.",
    )
    top_k = st.slider(
        "Top matching chunks",
        min_value=1,
        max_value=10,
        value=5,
        step=1,
    )

    st.divider()
    process_documents = st.button("Process documents")
    clear_index = st.button("Clear index")

    if clear_index:
        reset_index()
        st.success("Cleared all indexed documents and reset the app.")

    file_signature = None
    if uploaded_files:
        file_signature = get_file_signature(uploaded_files)
        st.write("**Uploaded files:**")
        for file in uploaded_files:
            st.write(f"- {file.name} ({getattr(file, 'size', 0)} bytes)")

    if "status_message" in st.session_state:
        st.caption(f"Status: {st.session_state['status_message']}")


main_column, side_column = st.columns([3, 1])

with main_column:
    if process_documents:
        if not uploaded_files:
            st.warning("Please upload one or more PDF/TXT files before processing.")
        else:
            if st.session_state["processed_signature"] == file_signature and st.session_state["vector_index"] is not None:
                st.info("Uploaded files already processed. Using cached index.")
                st.session_state["status_message"] = "Ready"
            else:
                st.session_state["status_message"] = "Processing documents..."
                documents: List[dict] = []
                total_chars = 0
                file_names = []
                with st.spinner("Extracting text and creating document chunks..."):
                    for uploaded_file in uploaded_files:
                        file_names.append(uploaded_file.name)
                        try:
                            text = extract_text(uploaded_file)
                        except ValueError as exc:
                            st.warning(str(exc))
                            continue
                        except Exception as exc:
                            st.error(f"Failed to read {uploaded_file.name}: {exc}")
                            continue

                        if not text.strip():
                            st.warning(f"No text found in {uploaded_file.name}.")
                            continue

                        total_chars += len(text)
                        chunks = split_text(text, chunk_size=chunk_size, overlap=chunk_overlap)
                        for chunk_index, chunk_text in enumerate(chunks, start=1):
                            documents.append(
                                {
                                    "text": chunk_text,
                                    "source": uploaded_file.name,
                                    "chunk_id": chunk_index,
                                }
                            )

                if not documents:
                    st.error("No valid document chunks were created. Please upload valid PDF or TXT files.")
                    st.session_state["status_message"] = "No documents indexed."
                else:
                    with st.spinner("Generating embeddings and indexing chunks..."):
                        try:
                            embeddings = create_embeddings(
                                [doc["text"] for doc in documents], model=EMBEDDING_MODEL
                            )
                            st.session_state["vector_index"] = build_vector_index(embeddings)
                            st.session_state["documents"] = documents
                            st.session_state["processed_signature"] = file_signature
                            st.session_state["index_summary"] = {
                                "file_count": len(set(file_names)),
                                "chunk_count": len(documents),
                                "sources": sorted(set(file_names)),
                                "total_characters": total_chars,
                            }
                            st.success(
                                f"Indexed {len(documents)} document chunks from {len(set(file_names))} file(s)."
                            )
                            st.session_state["status_message"] = "Index ready."
                        except Exception as exc:
                            st.error(f"Failed to build index: {exc}")
                            st.session_state["status_message"] = "Document processing failed."

    if st.session_state["vector_index"] is not None and st.session_state["documents"]:
        qa_tab, tools_tab = st.tabs(["Question Answering", "Consulting Tools"])

        with qa_tab:
            st.subheader("Question Answering")
            with st.form(key="query_form"):
                question = st.text_input(
                    "Enter your question here",
                    value=st.session_state.get("query", ""),
                    placeholder="What would you like to know about your documents?",
                )
                submit_query = st.form_submit_button("Search")

            if submit_query:
                if not question.strip():
                    st.warning("Please type a question before searching.")
                else:
                    st.session_state["query"] = question
                    with st.spinner("Retrieving relevant chunks and generating an answer..."):
                        try:
                            st.session_state["retrieved_chunks"] = retrieve_relevant_chunks(question, top_k=top_k)
                            st.session_state["answer"] = answer_query(
                                question, st.session_state["retrieved_chunks"], model=CHAT_MODEL
                            )
                        except Exception as exc:
                            st.error(f"Failed to generate an answer: {exc}")

            if st.session_state["answer"]:
                st.markdown("## Answer")
                st.write(st.session_state["answer"])
                display_supporting_chunks(st.session_state["retrieved_chunks"])
                download_report(
                    title="Question Answer Report",
                    query=st.session_state["query"],
                    output=st.session_state["answer"],
                    chunks=st.session_state["retrieved_chunks"],
                    filename="question-answer-report.md",
                )

        with tools_tab:
            tool_tabs = st.tabs(
                [
                    "Executive Summary",
                    "Compare Companies",
                    "Assumptions & Evidence",
                    "Hypotheses",
                    "Workflow Mapping",
                ]
            )

            with tool_tabs[0]:
                st.subheader("Executive Summary")
                with st.form(key="exec_form"):
                    exec_topic = st.text_input(
                        "Summary topic",
                        value="",
                        placeholder="Describe the topic or focus for the executive summary.",
                    )
                    generate_exec = st.form_submit_button("Generate executive summary")

                if generate_exec:
                    if not exec_topic.strip():
                        st.warning("Please enter a topic for the executive summary.")
                    else:
                        with st.spinner("Generating executive summary..."):
                            st.session_state["executive_chunks"] = retrieve_relevant_chunks(exec_topic, top_k=top_k)
                            st.session_state["executive_output"] = generate_executive_summary(
                                exec_topic,
                                st.session_state["executive_chunks"],
                                model=CHAT_MODEL,
                            )

                if st.session_state["executive_output"]:
                    st.markdown("## Executive summary")
                    st.write(st.session_state["executive_output"])
                    display_supporting_chunks(st.session_state["executive_chunks"])
                    download_report(
                        title="Executive Summary Report",
                        query=exec_topic,
                        output=st.session_state["executive_output"],
                        chunks=st.session_state["executive_chunks"],
                        filename="executive-summary-report.md",
                    )

            with tool_tabs[1]:
                st.subheader("Compare Companies")
                with st.form(key="compare_form"):
                    company_a = st.text_input("Company A", value="", placeholder="Enter the first company name")
                    company_b = st.text_input("Company B", value="", placeholder="Enter the second company name")
                    compare_focus = st.text_input(
                        "Comparison focus (optional)",
                        value="",
                        placeholder="e.g. market positioning, product strategy, or pricing",
                    )
                    generate_compare = st.form_submit_button("Generate comparison")

                if generate_compare:
                    if not company_a.strip() or not company_b.strip():
                        st.warning("Please enter both company names before generating the comparison.")
                    else:
                        with st.spinner("Generating company comparison..."):
                            compare_query = f"Compare {company_a} and {company_b}"
                            st.session_state["compare_chunks"] = retrieve_relevant_chunks(compare_query, top_k=top_k)
                            st.session_state["compare_output"] = generate_compare_companies(
                                company_a,
                                company_b,
                                compare_focus,
                                st.session_state["compare_chunks"],
                                model=CHAT_MODEL,
                            )

                if st.session_state["compare_output"]:
                    st.markdown("## Company comparison")
                    st.write(st.session_state["compare_output"])
                    table = parse_markdown_table(st.session_state["compare_output"])
                    if table is not None:
                        st.markdown("### Comparison table")
                        st.dataframe(table)
                    display_supporting_chunks(st.session_state["compare_chunks"])
                    download_report(
                        title="Company Comparison Report",
                        query=f"Compare {company_a} and {company_b}",
                        output=st.session_state["compare_output"],
                        chunks=st.session_state["compare_chunks"],
                        filename="company-comparison-report.md",
                    )

            with tool_tabs[2]:
                st.subheader("Assumptions & Evidence")
                with st.form(key="assumptions_form"):
                    assumptions_topic = st.text_input(
                        "Topic",
                        value="",
                        placeholder="Describe the topic or decision for assumptions and evidence.",
                    )
                    generate_assumptions = st.form_submit_button("Generate assumptions and evidence")

                if generate_assumptions:
                    if not assumptions_topic.strip():
                        st.warning("Please enter a topic before generating assumptions and evidence.")
                    else:
                        with st.spinner("Generating assumptions and evidence..."):
                            st.session_state["assumptions_chunks"] = retrieve_relevant_chunks(
                                assumptions_topic, top_k=top_k
                            )
                            st.session_state["assumptions_output"] = generate_assumptions_and_evidence(
                                assumptions_topic,
                                st.session_state["assumptions_chunks"],
                                model=CHAT_MODEL,
                            )

                if st.session_state["assumptions_output"]:
                    st.markdown("## Assumptions and evidence")
                    st.write(st.session_state["assumptions_output"])
                    display_supporting_chunks(st.session_state["assumptions_chunks"])
                    download_report(
                        title="Assumptions and Evidence Report",
                        query=assumptions_topic,
                        output=st.session_state["assumptions_output"],
                        chunks=st.session_state["assumptions_chunks"],
                        filename="assumptions-report.md",
                    )

            with tool_tabs[3]:
                st.subheader("Hypotheses")
                with st.form(key="hypotheses_form"):
                    hypotheses_topic = st.text_input(
                        "Topic",
                        value="",
                        placeholder="Describe the topic for hypothesis generation.",
                    )
                    generate_hypotheses = st.form_submit_button("Generate hypotheses")

                if generate_hypotheses:
                    if not hypotheses_topic.strip():
                        st.warning("Please enter a topic before generating hypotheses.")
                    else:
                        with st.spinner("Generating hypotheses..."):
                            st.session_state["hypotheses_chunks"] = retrieve_relevant_chunks(
                                hypotheses_topic, top_k=top_k
                            )
                            st.session_state["hypotheses_output"] = generate_hypotheses(
                                hypotheses_topic,
                                st.session_state["hypotheses_chunks"],
                                model=CHAT_MODEL,
                            )

                if st.session_state["hypotheses_output"]:
                    st.markdown("## Hypotheses")
                    st.write(st.session_state["hypotheses_output"])
                    display_supporting_chunks(st.session_state["hypotheses_chunks"])
                    download_report(
                        title="Hypotheses Report",
                        query=hypotheses_topic,
                        output=st.session_state["hypotheses_output"],
                        chunks=st.session_state["hypotheses_chunks"],
                        filename="hypotheses-report.md",
                    )

            with tool_tabs[4]:
                st.subheader("Workflow Mapping")
                with st.form(key="workflow_form"):
                    workflow_process = st.text_input(
                        "Process description",
                        value="",
                        placeholder="Describe the process to map from your documents.",
                    )
                    generate_workflow = st.form_submit_button("Generate workflow map")

                if generate_workflow:
                    if not workflow_process.strip():
                        st.warning("Please enter a process description before generating a workflow map.")
                    else:
                        with st.spinner("Generating workflow mapping..."):
                            st.session_state["workflow_chunks"] = retrieve_relevant_chunks(
                                workflow_process, top_k=top_k
                            )
                            st.session_state["workflow_output"] = generate_workflow_mapping(
                                workflow_process,
                                st.session_state["workflow_chunks"],
                                model=CHAT_MODEL,
                            )

                if st.session_state["workflow_output"]:
                    st.markdown("## Workflow mapping")
                    st.write(st.session_state["workflow_output"])
                    display_supporting_chunks(st.session_state["workflow_chunks"])
                    download_report(
                        title="Workflow Mapping Report",
                        query=workflow_process,
                        output=st.session_state["workflow_output"],
                        chunks=st.session_state["workflow_chunks"],
                        filename="workflow-report.md",
                    )
    else:
        st.info("Upload documents and click 'Process documents' to enable question answering and consulting tools.")

with side_column:
    st.header("Index details")
    if st.session_state["vector_index"] is None:
        st.write("No index created yet.")
    else:
        st.write("Your document index is ready for search.")
        st.write(
            f"**Total chunks:** {st.session_state['index_summary'].get('chunk_count', 0)}"
        )
        st.write(
            f"**Total files:** {st.session_state['index_summary'].get('file_count', 0)}"
        )
        st.write(
            f"**Total characters extracted:** {st.session_state['index_summary'].get('total_characters', 0)}"
        )
        if st.session_state["index_summary"].get("sources"):
            st.write("**Sources:**")
            for source in st.session_state["index_summary"]["sources"]:
                st.write(f"- {source}")
