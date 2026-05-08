import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from tools.catalogue_search import catalogue_search

load_dotenv()

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.5,
    api_key=os.environ.get("GROQ_API_KEY"),
)

# Explanation generation


def generate_explanations(books: list[dict], profile: dict) -> str:
    interests = ", ".join(profile.get("interests", []))

    book_list = "\n".join(
        f'{i + 1}. "{b["title"]}" by {b["author"]} ({b["year"]})\n'
        f"   Subjects: {b['subjects'][:100]}\n"
        f"   Description: {b['summary'][:200] if b['summary'] else 'No description available.'}"
        for i, b in enumerate(books)
    )

    prompt = f"""You are a helpful university librarian. A student is looking for books about: {interests}
    Here are the books you are recommending:
    {book_list}
    Write a short, friendly response presenting these recommendations.
    For each book, give one sentence explaining why it matches the student's interests.
    Keep the tone conversational, not formal. Do not repeat the subjects field verbatim."""

    response = llm.invoke(
        [
            SystemMessage(
                content="You are a helpful university librarian at the British University in Egypt."
            ),
            HumanMessage(content=prompt),
        ]
    )

    return response.content.strip()


# Follow-up handling

REJECTION_KEYWORDS = [
    "don't like",
    "not interested",
    "something else",
    "different",
    "another",
    "other",
    "not what i",
    "try again",
    "change",
    "instead",
]

AVAILABILITY_KEYWORDS = [
    "available",
    "availability",
    "borrow",
    "check out",
    "on shelf",
    "get this",
    "find this",
    "in stock",
    "on the shelf",
    "check this out",
    "check it out",
    "loan",
]


def is_rejection(user_message: str) -> bool:
    msg = user_message.lower()
    return any(kw in msg for kw in REJECTION_KEYWORDS)


def is_availability_query(user_message: str) -> bool:
    msg = user_message.lower()
    return any(kw in msg for kw in AVAILABILITY_KEYWORDS)


def find_target_book(user_message: str, books: list[dict]) -> dict:
    """Returns the book the user is most likely asking about."""
    msg = user_message.lower()

    # Check if user mentioned a book number (e.g. "the first book", "book 2")
    number_words = {
        "first": 0,
        "second": 1,
        "third": 2,
        "fourth": 3,
        "fifth": 4,
        "1": 0,
        "2": 1,
        "3": 2,
        "4": 3,
        "5": 4,
    }
    for word, idx in number_words.items():
        if word in msg and idx < len(books):
            return books[idx]

    # Check if any book title is mentioned
    for book in books:
        if book["title"].lower()[:15] in msg:
            return book

    # Default to first book
    return books[0]


def handle_followup(
    user_message: str, books: list[dict], profile: dict, history: list
) -> tuple[str, bool]:
    history.append(HumanMessage(content=user_message))

    if is_rejection(user_message):
        response = (
            "No problem! Tell me more about what you're looking for "
            "and I'll find something better suited to you."
        )
        return response, True

    # Use the catalogue tool for availability queries
    if is_availability_query(user_message):
        target = find_target_book(user_message, books)
        identifier = target.get("identifier", "")
        if identifier:
            tool_result = catalogue_search.invoke(identifier)
            response = f"Here's the live availability for '{target['title']}':\n\n{tool_result}"
            history.append(AIMessage(content=response))
            return response, False

    # General conversational follow-up
    context = "\n".join(f'- "{b["title"]}" by {b["author"]}' for b in books)

    history_text = "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'Librarian'}: {m.content}"
        for m in history[-7:-1]
    )

    prompt = f"""The student was recommended these books:
    {context}
    Conversation so far:
    {history_text}
    The student just said: "{user_message}"
    Reply naturally in one or two short paragraphs as the librarian. Do not simulate a conversation or write dialogue. Just respond directly to what the student said."""

    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a helpful university librarian at the British University in Egypt."
                )
            ),
            HumanMessage(content=prompt),
        ]
    )

    reply = response.content.strip()
    history.append(AIMessage(content=reply))
    return reply, False
