import os
import json
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.3, api_key=GROQ_API_KEY)

SYSTEM_PROMPT = """You are a library assistant that extracts reading preferences from user input.

Given a user's message, extract their preferences and return ONLY a valid JSON object with these fields:
- "interests": list of topics or subjects the user is interested in
- "preferred_subjects": list of academic/subject areas (e.g. computer science, history, business)
- "avoid": list of topics or subjects to avoid (empty list if none mentioned)
- "query": a clean search query string summarising what they want (used for semantic search)

Rules:
- Return ONLY the JSON object, no explanation, no markdown, no extra text
- If a field has no information, use an empty list
- The "query" field MUST always be in English regardless of the input language. Translate if necessary.
- Infer reasonable preferences even from vague input

Example input: "I want something about AI and deep learning, nothing too theoretical"
Example output:
{{
  "interests": ["artificial intelligence", "deep learning", "machine learning"],
  "preferred_subjects": ["computer science", "technology"],
  "avoid": ["theoretical", "mathematics heavy"],
  "query": "artificial intelligence deep learning practical"
}}"""

prompt = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", "{user_input}")]
)


def ensure_english_query(query: str, llm) -> str:
    """If query contains non-Latin characters, translate it to English."""
    if not any("\u0600" <= c <= "\u06ff" for c in query):
        return query  # already English
    response = llm.invoke(
        [
            SystemMessage(
                content="Translate the following text to English. Return only the translation, nothing else."
            ),
            HumanMessage(content=query),
        ]
    )
    return response.content.strip()


def extract_profile(user_input: str) -> dict:
    """
    Calls the LLM to extract a structured preference profile from user input.
    Returns a dict with keys: interests, preferred_subjects, avoid, query.
    Falls back to a basic profile if parsing fails.
    """
    chain = prompt | llm
    response = chain.invoke({"user_input": user_input})
    raw = response.content.strip()

    try:
        # Strip markdown code blocks if model adds them despite instructions
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        profile = json.loads(raw)
        profile["query"] = ensure_english_query(profile["query"], llm)
    except json.JSONDecodeError:
        # Fallback use the raw input as the query
        print("Warning: could not parse LLM response as JSON, using fallback profile.")
        profile = {
            "interests": [user_input],
            "preferred_subjects": [],
            "avoid": [],
            "query": user_input,
        }

    return profile
