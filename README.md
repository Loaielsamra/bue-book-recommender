# BUE Library Assistant

An intelligent library assistant system built with LangChain and LLMs that leverages Retrieval Augmented Generation (RAG) to provide personalized recommendations and information about the BUE library catalogue.

## Features

- **Multi-Agent System**: Specialized agents for different tasks
  - Agent Profiling: Builds user profiles
  - Agent Retrieval: Retrieves relevant books from the catalogue
  - Agent Ranking: Ranks books based on relevance
  - Agent Explanation: Explains recommendations

- **RAG Pipeline**: Uses FAISS vector store with sentence transformers for semantic search
- **LLM Integration**: Powered by Groq API for fast inference
- **Web Interface**: Streamlit-based user interface for interactive queries

## Project Structure

```
├── app.py                    # Streamlit web application
├── main.py                   # Main application entry point
├── build_vectorstore.py      # Script to build FAISS vectorstore
├── data/                     # Dataset files
│   ├── bue_books_dataset.csv       # Original books dataset
│   └── bue_books_cleaned.csv       # Cleaned dataset
├── agents/                   # LangChain agents
│   ├── agent_profiling.py
│   ├── agent_retrieval.py
│   ├── agent_ranking.py
│   └── agent_explanation.py
├── tools/                    # Custom tools
│   └── catalogue_search.py   # Book catalogue search tool
├── bue_vectorstore/          # FAISS vectorstore (generated)
├── runs/                     # TensorBoard evaluation logs
├── requirements.txt          # Python dependencies
└── .env                      # Environment variables
```

## Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment**:
   - Copy `.env` template and add your Groq API key:
     ```bash
     GROQ_API_KEY=your_api_key_here
     ```

3. **Build the vectorstore** (if not already built):
   ```bash
   python build_vectorstore.py
   ```

4. **Run the application**:
   ```bash
   streamlit run app.py
   ```

## Technologies

- **LangChain**: LLM application framework
- **Groq**: Fast LLM API
- **FAISS**: Vector similarity search
- **Sentence Transformers**: Text embeddings
- **Streamlit**: Web UI framework
- **LanGraph**: Agent orchestration
- **TensorBoard**: Evaluation visualization

## Requirements

See `requirements.txt` for all dependencies. Key packages:
- langchain & langchain ecosystem
- sentence-transformers
- faiss-cpu
- streamlit
- python-dotenv

## Usage

1. Start the Streamlit application
2. Enter your query in the interface
3. The system will:
   - Build your user profile
   - Retrieve relevant books from the catalogue
   - Rank results by relevance
   - Provide explanations for recommendations

## Evaluation

Training runs and evaluation metrics are logged in the `runs/` directory and can be visualized with TensorBoard:
```bash
tensorboard --logdir=runs/
```

## Notes

- The vectorstore is prebuilt and located in `bue_vectorstore/`
- API keys should be stored in `.env` and never committed to version control
- Large binary files are in the gitignore
