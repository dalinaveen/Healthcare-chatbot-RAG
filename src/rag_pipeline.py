from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_groq import ChatGroq
from src.build_faiss import load_faiss_index
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv()

def create_rag():
    # Load FAISS
    db = load_faiss_index()
    retriever = db.as_retriever(search_kwargs={"k": 3})

    # Groq LLM
    llm = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model="llama-3.1-8b-instant",
        temperature=0
    )

    # Prompt
    prompt = PromptTemplate(
        template="""
        Use ONLY the context to answer.
        Do NOT greet the user unless they say hi or hello.
        Do NOT introduce yourself in normal answers.
        If the answer is not in the context, say "I don't know".
        tell that content in better way to understand dont give textbook and style robotic.


        Context:
        {context}

        
        Question:
        {question}
        """,
        input_variables=["context", "question"]
    )

    rag_pipeline = (
        RunnableParallel(
            context=retriever,              # retrieve documents
            question=RunnablePassthrough()  # pass question forward
        )
        | prompt                            # build prompt
        | llm                               # generate answer
    )
    return rag_pipeline


def answer_question(query: str):
    chain = create_rag()
    result = chain.invoke(query)

    # result may be AIMessage or dict
    if hasattr(result, "content"):
        return result.content
    elif isinstance(result, dict) and "answer" in result:
        return result["answer"]
    return str(result)