import pdfplumber
from docx import Document


def extract_resume(uploaded_file):
    """
    Extracts text from uploaded PDF or DOCX resume.
    Returns extracted text as a string.
    """

    if uploaded_file is None:
        return ""

    file_name = uploaded_file.name.lower()

    try:
        # PDF Resume
        if file_name.endswith(".pdf"):
            text = ""
            with pdfplumber.open(uploaded_file) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            return text.strip()

        # DOCX Resume
        elif file_name.endswith(".docx"):
            doc = Document(uploaded_file)
            text = "\n".join(
                paragraph.text for paragraph in doc.paragraphs
                if paragraph.text.strip()
            )
            return text.strip()

        else:
            return ""

    except Exception as e:
        print(f"Resume Parsing Error: {e}")
        return ""