import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.2,
    api_key=os.environ.get("GROQ_API_KEY"),
)

SCORE_THRESHOLD = 0.70  # lower is better, drop above this
MIN_RESULTS = 3
FINAL_K = 5  # number of books to return after ranking


def filter_by_score(books: list[dict]) -> list[dict]:
    """Drop books with similarity score above the threshold."""
    return [b for b in books if b["score"] <= SCORE_THRESHOLD]


def filter_by_avoid(books: list[dict], avoid: list[str]) -> list[dict]:
    """Drop books whose title or subjects contain any term the user wants to avoid."""
    if not avoid:
        return books
    filtered = []
    for book in books:
        text = (book["title"] + " " + book["subjects"]).lower()
        if not any(term.lower() in text for term in avoid):
            filtered.append(book)
    return filtered


def ensure_diversity(books: list[dict], final_k: int) -> list[dict]:
    """
    Simple diversity filter — avoids returning multiple books with near-identical
    DDC numbers (same narrow subject). Keeps the best-scoring one per DDC prefix.
    """
    seen_ddc = {}
    diverse = []
    others = []

    for book in books:
        # Use first 4 chars of DDC as the subject bucket
        ddc_prefix = str(book.get("ddc", ""))[:4]
        if ddc_prefix not in seen_ddc:
            seen_ddc[ddc_prefix] = True
            diverse.append(book)
        else:
            others.append(book)

    # Fill up to final_k with non-diverse results if needed
    result = diverse[:final_k]
    if len(result) < final_k:
        result += others[: final_k - len(result)]

    return result


def llm_rerank(books: list[dict], profile: dict) -> list[dict]:
    """
    Asks the LLM to re-rank the filtered candidates based on the user profile.
    Returns books in the LLM's preferred order.
    Falls back to original order if parsing fails.
    """
    if len(books) <= 1:
        return books

    book_list = "\n".join(
        f"{i + 1}. {b['title']} by {b['author']} ({b['year']}) — Subjects: {b['subjects'][:80]}"
        for i, b in enumerate(books)
    )

    user_interests = ", ".join(profile.get("interests", []))

    prompt = f"""A user wants books about: {user_interests}
    Rank these books from MOST to LEAST relevant. Prioritise books whose title and subjects directly match the user's interests. Deprioritise books that only partially match.
    {book_list}
    Return ONLY a comma-separated list of the original numbers in your preferred order.
    Example: 3,1,5,2,4"""

    try:
        response = llm.invoke(
            [
                SystemMessage(
                    content="You are a librarian helping rank book recommendations."
                ),
                HumanMessage(content=prompt),
            ]
        )
        order = [int(x.strip()) - 1 for x in response.content.strip().split(",")]
        order = [i for i in order if 0 <= i < len(books)]
        if len(order) == len(books):
            return [books[i] for i in order]
    except Exception:
        pass

    return books


def filter_false_positives(books: list[dict], profile: dict) -> list[dict]:
    """
    Drops books whose subjects have no meaningful overlap with user interests.
    Matches on full phrases rather than individual words to avoid false matches
    like 'machine tools' matching 'machine learning'.
    """
    interests = [
        i.lower()
        for i in profile.get("interests", []) + profile.get("preferred_subjects", [])
    ]
    filtered = []
    for book in books:
        book_text = (book["subjects"] + " " + book["title"]).lower()
        matched = any(phrase in book_text for phrase in interests)
        # Also keep very strong similarity scores regardless
        if matched or book["score"] < 0.55:
            filtered.append(book)
    return filtered


def deduplicate(books: list[dict]) -> list[dict]:
    """Remove duplicate titles keeping the first occurrence."""
    seen = set()
    unique = []
    for book in books:
        title = book["title"].strip().lower()
        if title not in seen:
            seen.add(title)
            unique.append(book)
    return unique


def rank_and_filter(books: list[dict], profile: dict) -> tuple[list[dict], bool]:
    """
    Filters and re-ranks candidate books based on the user profile.

    Returns:
        (shortlist, needs_more) where needs_more=True signals the LangGraph
        pipeline to loop back to Agent 2 for more candidates.
    """
    # Step 1: drop weak similarity matches
    books = filter_by_score(books)

    books = filter_false_positives(books, profile)

    books = deduplicate(books)
    # Step 2: drop books matching avoid terms
    books = filter_by_avoid(books, profile.get("avoid", []))

    # Step 3: check if we have enough to work with
    if len(books) < MIN_RESULTS:
        return books, True  # signal loop back

    # Step 4: LLM re-ranking
    books = llm_rerank(books, profile)

    # Step 5: diversity filter then trim to final_k
    books = ensure_diversity(books, FINAL_K)

    return books, False
