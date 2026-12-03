import pymupdf

from app.core.exceptions import ExtractionError, UnsupportedFileTypeError

SUPPORTED_EXTENSIONS = ("pdf", "txt")


def get_extension(filename: str) -> str:
    return filename.lower().rsplit(".", 1)[-1] if "." in filename else ""


def extract_text(file_content: bytes, filename: str) -> str:
    """Extract plain text from a PDF or TXT file."""

    extension = get_extension(filename)

    if extension == "pdf":
        return _extract_pdf(file_content)

    if extension == "txt":
        return _extract_txt(file_content)

    raise UnsupportedFileTypeError("Only PDF and TXT files are supported.")


def _extract_pdf(file_content: bytes) -> str:
    try:
        with pymupdf.open(stream=file_content, filetype="pdf") as document:
            pages = [page.get_text() for page in document]
    except Exception as error:  # pymupdf raises several unrelated types
        raise ExtractionError("The PDF could not be read.") from error
    return "\n".join(pages).strip()


def _extract_txt(file_content: bytes) -> str:
    try:
        return file_content.decode("utf-8-sig").strip()
    except UnicodeDecodeError as error:
        raise ExtractionError("The text file must be UTF-8 encoded.") from error
