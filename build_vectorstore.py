import pandas as pd
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from tqdm import tqdm

DATASET_PATH = "bue_books_cleaned.csv"
VECTORSTORE_PATH = "bue_vectorstore"

# Multilingual model chosen because the catalogue contains Arabic, English,
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEVICE = "cpu"

df = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")
df = df[df["text_to_embed"].fillna("").str.len() > 20]
print(f"Loaded {len(df):,} books")

documents = []
for _, row in tqdm(df.iterrows(), total=len(df), desc="Building documents"):
    documents.append(
        Document(
            page_content=str(row["text_to_embed"]),
            metadata={
                "identifier": str(row.get("identifier", "")),
                "title": str(row["title"]),
                "author": str(row.get("author", "")),
                "isbn": str(row.get("isbn", "")),
                "year": str(row.get("year", "")),
                "ddc": str(row.get("ddc", "")),
                "subjects": str(row.get("subjects", "")),
                "summary": str(row.get("summary", "")),
                "publisher": str(row.get("publisher", "")),
            },
        )
    )

print("\nLoading embedding model")
embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": DEVICE},
    encode_kwargs={"normalize_embeddings": True},
)

print(f"Embedding {len(documents):,} documents")

CHUNK_SIZE = 1000
vectorstore = None

vectorstore = FAISS.from_documents(documents, embedding_model)
vectorstore.save_local(VECTORSTORE_PATH)
print(f"\nVector store saved to '{VECTORSTORE_PATH}/'")
