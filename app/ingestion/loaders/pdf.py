import logfire
from pathlib import Path
from docling.document_converter import DocumentConverter

# Initialize once and reuse across PDF files
converter = DocumentConverter()


def parse_pdf(file_path: str) -> str:
    """
    Extract text from a PDF locally using Docling.

    Preserves document structure, reading order, headings,
    tables and other document elements.

    Returns structured Markdown as a string.
    """
    with logfire.span("PDF Parsing (Docling)", filename=file_path):
        try:
            pdf_path = Path(file_path)

            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF file not found: {file_path}")

            result = converter.convert(str(pdf_path))

            # Export extracted document as structured Markdown
            full_text = result.document.export_to_markdown()

            if not full_text or not full_text.strip():
                logfire.warning(
                    f"No text extracted from {file_path}. "
                    "File may be image-based or contain no readable content."
                )
                return ""

            logfire.info(
                f"Successfully extracted {len(full_text)} characters "
                f"from {file_path}."
            )

            return full_text

        except Exception as e:
            logfire.error(f"PDF Parse Failed for {file_path}: {e}")
            raise
