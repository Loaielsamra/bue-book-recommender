import os
from typing import TypedDict
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from agents.agent_profiling import extract_profile
from agents.agent_retrieval import retrieve_books
from agents.agent_ranking import rank_and_filter, MIN_RESULTS
from agents.agent_explanation import generate_explanations, handle_followup

load_dotenv()

print("Loading vector store...")
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
vectorstore = FAISS.load_local(
    "bue_vectorstore", embedding_model, allow_dangerous_deserialization=True
)
print("Ready.\n")

# Shared state


class State(TypedDict):
    user_input: str  # raw user message
    profile: dict  # output of Agent 1
    candidates: list  # output of Agent 2
    shortlist: list  # output of Agent 3
    response: str  # output of Agent 4
    history: list  # conversation history for follow-up
    needs_more: bool  # Agent 3 signals retrieval loop
    retrieval_attempts: int  # guards against infinite loop in retrieval


# Nodes


def node_profiling(state: State) -> State:
    print("[Agent 1] Extracting user profile...")
    profile = extract_profile(state["user_input"])
    print(f"  Query: {profile['query']}")
    return {**state, "profile": profile, "retrieval_attempts": 0}


def node_retrieval(state: State) -> State:
    attempts = state.get("retrieval_attempts", 0)
    profile = state["profile"]
    print(f"[Agent 2] Retrieving books (attempt {attempts + 1})...")

    # On retry, broaden the query by adding subject terms
    query = profile["query"]
    if attempts > 0:
        extra = " ".join(profile.get("preferred_subjects", []))
        query = f"{query} {extra}".strip()
        print(f"  Broadened query: {query}")

    # Retrieve more candidates on each retry
    k = 20 + (attempts * 10)
    books = retrieve_books({**profile, "query": query}, vectorstore, k=k)
    existing = state.get("candidates", [])

    # Merge with previous candidates while avoiding duplicates
    seen = {b["title"].lower() for b in existing}
    new = [b for b in books if b["title"].lower() not in seen]
    merged = existing + new

    print(f"  {len(merged)} total candidates")
    return {**state, "candidates": merged, "retrieval_attempts": attempts + 1}


def node_ranking(state: State) -> State:
    print("[Agent 3] Ranking and filtering...")
    shortlist, needs_more = rank_and_filter(state["candidates"], state["profile"])
    print(f"  {len(shortlist)} books in shortlist — needs_more={needs_more}")
    return {**state, "shortlist": shortlist, "needs_more": needs_more}


def node_explanation(state: State) -> State:
    print("[Agent 4] Generating recommendations...")
    if not state["shortlist"]:
        response = (
            "I'm sorry, I couldn't find any books on that topic in the BUE library catalogue. "
            "Could you try a different topic or broaden your search?"
        )
        return {**state, "response": response}
    response = generate_explanations(state["shortlist"], state["profile"])
    return {**state, "response": response}


def route_after_ranking(state: State) -> str:
    # Stop retrying after 3 attempts to avoid infinite loops
    if state["needs_more"] and state["retrieval_attempts"] < 3:
        return "retrieval"
    return "explanation"


# Build graph

builder = StateGraph(State)

builder.add_node("profiling", node_profiling)
builder.add_node("retrieval", node_retrieval)
builder.add_node("ranking", node_ranking)
builder.add_node("explanation", node_explanation)

builder.add_edge(START, "profiling")
builder.add_edge("profiling", "retrieval")
builder.add_edge("retrieval", "ranking")
builder.add_edge("explanation", END)

builder.add_conditional_edges(
    "ranking",
    route_after_ranking,
    {"retrieval": "retrieval", "explanation": "explanation"},
)

graph = builder.compile()


def run():
    print("BUE Library Book Recommender")
    print("Type your interests or 'quit' to exit.\n")

    history = []
    shortlist = []
    profile = {}

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not user_input:
            continue

        # If we have active recommendations, handle as follow-up
        if shortlist:
            response, restart = handle_followup(user_input, shortlist, profile, history)
            print(f"\nLibrarian: {response}\n")
            if restart:
                shortlist = []
                profile = {}
            continue

        # Otherwise run the full pipeline
        initial_state: State = {
            "user_input": user_input,
            "profile": {},
            "candidates": [],
            "shortlist": [],
            "response": "",
            "history": history,
            "needs_more": False,
            "retrieval_attempts": 0,
        }

        result = graph.invoke(initial_state)
        shortlist = result["shortlist"]
        profile = result["profile"]
        response = result["response"]

        print(f"\nLibrarian: {response}\n")


if __name__ == "__main__":
    run()
