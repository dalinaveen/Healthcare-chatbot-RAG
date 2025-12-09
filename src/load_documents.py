import os,io
import fitz
import pytesseract
from PIL import Image
from langchain_core.documents import Document   
BASE_DIR =os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR =os.path.join(BASE_DIR,'data')


def extract_text_with_ocr(pdf_path):
    pdf = fitz.open(pdf_path)
    all_text = ""

    for page_num, page in enumerate(pdf):
        text = page.get_text("text")

        if text.strip():
            # Normal text PDF → use extracted text
            all_text += text + "\n"
        else:
            # Scanned page → OCR required
            pix = page.get_pixmap()
            img = Image.open(io.BytesIO(pix.tobytes()))
            ocr_text = pytesseract.image_to_string(img)
            all_text += ocr_text + "\n"

    return all_text


def load_documents():
    files =[
        os.path.join(DATA_DIR,'Chapter-5.pdf'),
        os.path.join(DATA_DIR,'Diabetes-Mellitus-English.pdf')
    ]
    docs=[]
    for f in files:
        #print("Processing:", f, "| Exists:", os.path.exists(f))
        extracted = extract_text_with_ocr(f)
        #print("\nSample:\n", extracted[:600])
        # convert extracted text into Document chunks
        pages = extracted.split("\n\n")
        for p in pages:
            if p.strip():
                docs.append(Document(page_content=p))   # <-- correct

    #print("Total docs returned:", len(docs))
    return docs


