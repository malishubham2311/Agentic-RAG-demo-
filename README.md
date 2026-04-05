# 🤖 Agentic RAG System

A smart question-answering system that combines local document search with live web search to answer any question accurately.

## 🧠 How It Works

1. User asks a question
2. System decides: can the local PDF answer this?
3. If **Yes** → searches the local PDF using a vector database
4. If **No** → searches the web using Serper API
5. LLM generates a final answer using the retrieved context

## 🛠️ Tech Stack

- **LLM** - Groq (llama-3.3-70b-versatile)
- **Vector Database** - FAISS
- **Embeddings** - HuggingFace sentence-transformers
- **PDF Loader** - LangChain PyPDFLoader
- **Web Search** - Serper API
- **Framework** - LangChain

## ⚙️ Setup Instructions

### 1. Clone the repository
git clone https://github.com/yourusername/agentic-rag.git
cd agentic-rag

### 2. Create a virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

### 3. Install dependencies
pip install -r requirements.txt

### 4. Set up API keys
Create a `.env` file in the root folder:
GROQ_API_KEY=your_groq_api_key
SERPER_API_KEY=your_serper_api_key

### 5. Add your PDF
Place your PDF file in the root folder and update `pdf_path` in `main.py`

### 6. Run the project
python main.py

## 🔑 API Keys Required

| API | Free? | Link |
|-----|-------|------|
| Groq | ✅ Yes | https://console.groq.com |
| Serper | ✅ Yes | https://serper.dev |

## 📁 Project Structure

agentic-rag/
├── main.py           # Main application code
├── requirements.txt  # Python dependencies
├── .env              # API keys (never upload this!)
├── .gitignore        # Files to ignore in Git
└── README.md         # Project documentation

## 💡 Example Questions

Questions answered from PDF:
- "What is generative AI?"
- "What are the risks of generative AI?"

Questions answered from web:
- "What is Agentic RAG?"
- "Latest developments in AI agents?"