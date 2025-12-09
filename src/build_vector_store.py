import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.load_documents import load_documents
from src.clean_and_chunk_ import clean_documents, chunk_documents
from src.build_faiss import build_faiss_index

def loading():
    print("Loading documents...")
    docs = load_documents()

    print("Cleaning documents...")
    cleaned = clean_documents(docs)

    print("Chunking documents...")
    chunks = chunk_documents(cleaned)

    print("Building FAISS index...")
    build_faiss_index(chunks)

    print("FAISS index successfully created!")



#main.py calling ->answer_question() from rag_pipeline.py there it calling ->create_rag() in this function it calling 
#->load_faiss_index() from build_faiss.py in that only embedding_model = get_embeddings() return FAISS.load_local("vector_store", embedding_model, allow_dangerous_deserialization=True)
# only happing 