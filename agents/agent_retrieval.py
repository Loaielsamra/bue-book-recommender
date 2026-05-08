from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
import os
from dotenv import load_dotenv

load_dotenv()

VECTORSTORE_PATH = "bue_vectorstore"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEVICE = "cpu"

embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": DEVICE},
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = FAISS.load_local(
    VECTORSTORE_PATH, embedding_model, allow_dangerous_deserialization=True
)

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.3,
    api_key=os.environ.get("GROQ_API_KEY"),
)


def expand_query(query: str) -> list[str]:
    """Expands a search query into related terms."""
    response = llm.invoke(
        [
            SystemMessage(
                content="You are a search query expander for a library system."
            ),
            HumanMessage(
                content=(
                    f"Expand this query into 5-8 related terms and broader concepts "
                    f"for finding books in a library catalogue.\n"
                    f"Query: {query}\n"
                    f"Return ONLY a comma-separated list. Nothing else."
                )
            ),
        ]
    )
    terms = [t.strip() for t in response.content.split(",") if t.strip()]
    print(f"  Expanded to: {terms[:3]}...")
    return [query] + terms


def retrieve_books(profile: dict, vectorstore, k: int) -> list[dict]:
    queries = expand_query(profile["query"])
    seen = set()
    books = []

    for q in queries:
        results = vectorstore.similarity_search_with_score(q, k=10)
        for doc, score in results:
            title = doc.metadata["title"]
            if title not in seen:
                seen.add(title)
                meta = doc.metadata
                books.append(
                    {
                        "title": meta.get("title", ""),
                        "author": meta.get("author", ""),
                        "year": meta.get("year", ""),
                        "isbn": meta.get("isbn", ""),
                        "ddc": meta.get("ddc", ""),
                        "subjects": meta.get("subjects", ""),
                        "summary": meta.get("summary", ""),
                        "score": round(float(score), 4),
                        "identifier": meta.get("identifier", ""),
                    }
                )

    books.sort(key=lambda x: x["score"])
    return books[:k]


if __name__ == "__main__":
    test_profiles = [
        {"query": "stoicism", "interests": ["stoicism"], "avoid": []},
        {
            "query": "machine learning data science",
            "interests": ["machine learning"],
            "avoid": [],
        },
        {
            "query": "ancient egypt roman history",
            "interests": ["ancient history"],
            "avoid": [],
        },
    ]

    for profile in test_profiles:
        print(f"\nQuery: '{profile['query']}'")
        books = retrieve_books(profile, vectorstore, k=5)
        print(f"  Retrieved {len(books)} books:")
        for i, book in enumerate(books, 1):
            print(
                f"    {i}. {book['title'][:60]} ({book['year']})  score={book['score']}"
            )
