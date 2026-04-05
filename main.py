import os
import requests
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

# Single LLM for everything
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    max_tokens=500,
    timeout=None,
    max_retries=2,
)


def check_local_knowledge(query, context):
    """Decide if local PDF can answer the query"""
    prompt = f"""Can the following text answer this question? Reply with only Yes or No.

Question: {query}
Text: {context[:1500]}

Answer (Yes or No):"""
    response = llm.invoke(prompt)
    return response.content.strip().lower().startswith("yes")


def search_web(query):
    """Search the web using Serper API and return top snippets"""
    url = "https://google.serper.dev/search"
    headers = {
        "X-API-KEY": SERPER_API_KEY,
        "Content-Type": "application/json"
    }
    payload = {"q": query, "num": 5}
    response = requests.post(url, headers=headers, json=payload)
    data = response.json()

    snippets = []
    if "organic" in data:
        for item in data["organic"][:5]:
            title = item.get("title", "")
            snippet = item.get("snippet", "")
            if snippet:
                snippets.append(f"{title}: {snippet}")

    return "\n".join(snippets)


def setup_vector_db(pdf_path):
    """Setup vector database from PDF"""
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )
    vector_db = FAISS.from_documents(chunks, embeddings)
    return vector_db


def get_local_content(vector_db, query):
    """Get relevant chunks from vector database"""
    docs = vector_db.similarity_search(query, k=3)
    return " ".join([doc.page_content for doc in docs])


def generate_final_answer(context, query):
    """Generate final answer using LLM"""
    messages = [
        ("system", "You are a helpful assistant. Use the provided context to answer the query accurately. Be concise."),
        ("system", f"Context: {context[:3000]}"),
        ("human", query),
    ]
    response = llm.invoke(messages)
    return response.content


def process_query(query, vector_db, local_context):
    """Main pipeline: route → retrieve → answer"""
    print(f"\nProcessing query: {query}")

    can_answer_locally = check_local_knowledge(query, local_context)
    print(f"Can answer locally: {can_answer_locally}")

    if can_answer_locally:
        context = get_local_content(vector_db, query)
        print("Retrieved context from local PDF ✅")
    else:
        print("Searching the web... 🌐")
        context = search_web(query)
        print("Retrieved context from web ✅")

    answer = generate_final_answer(context, query)
    return answer


def main():
    pdf_path = "genai-principles.pdf"

    print("Setting up vector database... (this may take a minute)")
    vector_db = setup_vector_db(pdf_path)
    print("Vector database ready! ✅")

    local_context = get_local_content(vector_db, "")

    print("\n🤖 Agentic RAG is ready! Type 'exit' to quit.\n")
    while True:
        query = input("Ask a question: ").strip()
        if query.lower() == "exit":
            print("Goodbye! 👋")
            break
        if not query:
            print("Please enter a question.")
            continue
        result = process_query(query, vector_db, local_context)
        print("\n--- Final Answer ---")
        print(result)
        print("-------------------\n")


if __name__ == "__main__":
    main()