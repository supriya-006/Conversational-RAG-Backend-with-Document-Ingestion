class AppError(Exception):
    """Base class for errors that map cleanly to an HTTP response."""

    status_code: int = 500

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class UnsupportedFileTypeError(AppError):
    status_code = 415


class FileTooLargeError(AppError):
    status_code = 413


class EmptyDocumentError(AppError):
    status_code = 422


class ExtractionError(AppError):
    status_code = 422


class DocumentNotFoundError(AppError):
    status_code = 404


class UpstreamServiceError(AppError):
    """Raised when OpenAI, Qdrant or Redis fails or is unreachable."""

    status_code = 502
