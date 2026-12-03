
import fitz


def extract_text(file_content: bytes, filename: str) -> str:
    """Extract text from PDF or TXT files."""

    extension = filename.lower().split(".")[-1]

    if extension == "pdf":
        document = fitz.open(stream=file_content, filetype="pdf")
        text = "\n".join(
            page.get_text() for page in document
        )
        document.close()
        return text.strip()

    if extension == "txt":
        return file_content.decode("utf-8-sig").strip()

    raise ValueError("Only PDF and TXT files are supported.")
