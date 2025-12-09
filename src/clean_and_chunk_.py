import re 
from langchain_text_splitters import RecursiveCharacterTextSplitter

# -------------------------
# CLEANING FUNCTION
# -------------------------
def clean_text(text):
    # remove newlines
    text = text.replace("\n", " ")
    text = " ".join(text.split()) # remove extra spaces
    text = re.sub(r"Page\s*\d+", "", text)  # remove page numbers like "Page 3"
    return text

def clean_documents(docs):
    cleaned = []
    for d in docs:
        content =d.page_content
        if not content or content.strip() == "":
            continue
        content =clean_text(content)
        d.page_content = content
        cleaned.append(d)
    return cleaned

# -------------------------
# CHUNKING FUNCTION
# -------------------------
def chunk_documents(clean_docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=60
    )
    return splitter.split_documents(clean_docs)


    