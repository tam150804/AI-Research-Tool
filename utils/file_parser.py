from io import BytesIO

import PyPDF2


def read_text_from_pdf(file) -> str:
    reader = PyPDF2.PdfReader(file)
    text = []

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text.append(page_text)

    return "\n\n".join(text).strip()


def read_text_from_txt(file) -> str:
    if hasattr(file, "read"):
        raw = file.read()
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="ignore")
        return raw
    raise ValueError("Uploaded TXT file is not readable.")


def extract_text(file) -> str:
    filename = file.name.lower()
    if filename.endswith(".pdf"):
        return read_text_from_pdf(BytesIO(file.getvalue()))
    if filename.endswith(".txt"):
        return read_text_from_txt(BytesIO(file.getvalue()))
    raise ValueError(f"Unsupported file type: {file.name}")
