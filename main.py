import streamlit as st
import os,sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rag_pipeline import answer_question
from src.build_vector_store import loading

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Healthcare Diabetes Assistant",
    page_icon="💊",
    layout="wide",
)

# ---------------- CUSTOM CSS ----------------
st.markdown(
    """
    <style>
        .title-style {
            font-size: 32px;
            font-weight: 700;
            color: #1E88E5;
        }
        .subtitle-style {
            font-size: 16px;
            color: #424242;
        }
    </style>
    """,
    unsafe_allow_html=True,
)
# ---------------- BUILD FAISS ONLY ONCE ----------------
if "faiss_ready" not in st.session_state:
    with st.spinner("Setting up the system… Please wait…"):
        loading()
    st.success("System initialized! You can ask questions now.")
# ---------------- SIDEBAR (Documents & Info) ----------------
st.sidebar.title("📄 Documents Used")

data_path = "data"
if os.path.exists(data_path):
    pdfs = [f for f in os.listdir(data_path) if f.endswith(".pdf")]
    if pdfs:
        for p in pdfs:
            st.sidebar.write(f"- **{p}**")
    else:
        st.sidebar.warning("No PDF documents found.")
else:
    st.sidebar.error("Data folder missing.")

st.sidebar.markdown("---")
st.sidebar.info("This chatbot answers diabetes-related questions using medical PDFs.")

# ---------------- HEADER ----------------
st.markdown('<p class="title-style">💊 Healthcare Diabetes RAG Assistant</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle-style">Ask diabetes-related questions. The bot answers strictly from medical PDFs.</p>', unsafe_allow_html=True)
st.subheader("💬 Ask a Question")
# User input
# Input field
query = st.text_input("Type your question about diabetes:", placeholder="e.g., What are the symptoms of diabetes?")
st.markdown("---")



# Process the question
if st.button("Submit"):
    if query.strip():
        with st.spinner("Thinking..."):
            response = answer_question(query)
        st.success(response)
    else:
        st.warning("Please enter a valid question.")
