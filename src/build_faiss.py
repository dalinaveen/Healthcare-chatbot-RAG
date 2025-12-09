import os,sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from langchain_community.vectorstores import FAISS
from embeddings import get_embeddings

def build_faiss_index(chunks):
    embedding_model = get_embeddings()

    faiss_db = FAISS.from_documents(chunks, embedding_model)

    if not os.path.exists("vector_store"):
        os.makedirs("vector_store")

    faiss_db.save_local("vector_store")
    print("FAISS index created and saved successfully!")


def load_faiss_index():
    embedding_model = get_embeddings()
    return FAISS.load_local("vector_store", embedding_model, allow_dangerous_deserialization=True)
