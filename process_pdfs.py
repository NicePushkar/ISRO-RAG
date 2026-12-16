
import fitz

from pathlib import Path


# -----------------------------------------
# DIRECTORY CONFIGURATION
# -----------------------------------------

BASE_DIR = Path("data")

PDF_DIR = BASE_DIR / "raw" / "pdfs"

OUTPUT_DIR = (
    BASE_DIR / "extracted" / "pdf_text"
)


# -----------------------------------------
# CREATE OUTPUT DIRECTORY
# -----------------------------------------

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# -----------------------------------------
# PDF TEXT EXTRACTION
# -----------------------------------------

def extract_pdf(pdf_path):

    relative_path = pdf_path.relative_to(
        PDF_DIR
    )

    output_path = (
        OUTPUT_DIR / relative_path.with_suffix(".txt")
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    try:

        document = fitz.open(pdf_path)

        extracted_text = []

        for page_number, page in enumerate(document):

            text = page.get_text("text")

            if text.strip():

                extracted_text.append(
                    f"\n--- Page {page_number + 1} ---\n{text}"
                )

        final_text = "\n".join(extracted_text)

        document.close()

        # Detect PDFs without extractable text
        if not final_text.strip():

            print(
                f"NO TEXT - OCR REQUIRED LATER: {pdf_path}"
            )

            return

        # Save extracted text
        output_path.write_text(
            final_text,
            encoding="utf-8"
        )

        print(
            f"Extracted successfully: {pdf_path.name}"
        )

    except Exception as e:

        print(
            f"FAILED: {pdf_path} | Error: {e}"
        )


# -----------------------------------------
# PROCESS ALL PDFs
# -----------------------------------------

def main():

    pdf_files = list(
        PDF_DIR.rglob("*.pdf")
    )

    if not pdf_files:

        print("No PDF files found.")

        return

    print(
        f"Found {len(pdf_files)} PDF files."
    )

    for pdf_path in pdf_files:

        extract_pdf(pdf_path)

    print("\nPDF processing completed.")


# -----------------------------------------
# ENTRY POINT
# -----------------------------------------

if __name__ == "__main__":

    main()
