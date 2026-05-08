import streamlit as st
import sys
import os

st.set_page_config(
    page_title="BUE Library Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

bg = "#0f1117"
border = "#2e3250"
text = "#e8eaf0"
subtext = "#8b90a8"
accent = "#c9a84c"
accent2 = "#1a3a6b"
chat_user = "#1a3a6b"
chat_bot = "#1e2130"
input_bg = "#1a1d27"
sidebar_bg = "#13151f"

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {{
    font-family: 'DM Sans', sans-serif;
    background-color: {bg};
    color: {text};
}}

#MainMenu, footer, header {{ visibility: hidden; }}
.block-container {{ padding: 0 2rem 2rem 2rem !important; max-width: 100% !important; }}

[data-testid="stSidebar"] {{
    background-color: {sidebar_bg} !important;
    border-right: 1px solid {border};
}}
[data-testid="stSidebar"] * {{ color: {text} !important; }}

.bue-header {{
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 1.2rem 0 1rem 0;
    border-bottom: 1px solid {border};
    margin-bottom: 1.5rem;
}}
.bue-header h1 {{
    font-family: 'Playfair Display', serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: {text};
    margin: 0;
    line-height: 1.2;
}}
.bue-header span {{
    font-size: 0.8rem;
    color: {subtext};
    font-weight: 300;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}}

.chat-row {{ display: flex; margin-bottom: 1rem; gap: 0.75rem; align-items: flex-start; }}
.chat-row.user {{ flex-direction: row-reverse; }}

.avatar {{
    width: 36px; height: 36px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem; flex-shrink: 0; font-weight: 600;
}}
.avatar.user {{ background: {accent2}; color: white; }}
.avatar.bot  {{ background: {accent};  color: white; }}

.bubble {{
    max-width: 75%;
    padding: 0.85rem 1.1rem;
    border-radius: 16px;
    font-size: 0.92rem;
    line-height: 1.6;
    color: {text};
}}
.bubble.user {{
    background: {chat_user};
    color: white;
    border-bottom-right-radius: 4px;
}}
.bubble.bot {{
    background: {chat_bot};
    border: 1px solid {border};
    border-bottom-left-radius: 4px;
    color: {text};
}}

.hist-item {{
    padding: 0.5rem 0.75rem;
    border-radius: 8px;
    font-size: 0.82rem;
    color: {subtext};
    border-left: 2px solid {border};
    margin-bottom: 0.4rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}

.thinking {{
    display: flex; gap: 5px; align-items: center; padding: 0.6rem 0;
}}
.thinking span {{
    width: 8px; height: 8px; border-radius: 50%;
    background: {accent}; opacity: 0.4;
    animation: bounce 1.2s infinite;
}}
.thinking span:nth-child(2) {{ animation-delay: 0.2s; }}
.thinking span:nth-child(3) {{ animation-delay: 0.4s; }}
@keyframes bounce {{
    0%, 80%, 100% {{ transform: translateY(0); opacity: 0.4; }}
    40% {{ transform: translateY(-6px); opacity: 1; }}
}}

.stChatInput > div {{
    background: {input_bg} !important;
    border: 1px solid {border} !important;
    border-radius: 12px !important;
}}

.stButton > button {{
    background: {accent2} !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.82rem !important;
    padding: 0.4rem 1rem !important;
    transition: opacity 0.15s !important;
}}
.stButton > button:hover {{ opacity: 0.85 !important; }}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_pipeline():
    sys.path.insert(0, os.path.dirname(__file__))
    from dotenv import load_dotenv

    load_dotenv()

    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    from langgraph.graph import StateGraph, START, END
    from typing import TypedDict

    from agents.agent_profiling import extract_profile
    from agents.agent_retrieval import retrieve_books
    from agents.agent_ranking import rank_and_filter
    from agents.agent_explanation import generate_explanations, handle_followup

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = FAISS.load_local(
        "bue_vectorstore", embedding_model, allow_dangerous_deserialization=True
    )

    class State(TypedDict):
        user_input: str
        profile: dict
        candidates: list
        shortlist: list
        response: str
        history: list
        needs_more: bool
        retrieval_attempts: int

    def node_profiling(state):
        profile = extract_profile(state["user_input"])
        return {**state, "profile": profile, "retrieval_attempts": 0}

    def node_retrieval(state):
        attempts = state.get("retrieval_attempts", 0)
        profile = state["profile"]
        query = profile["query"]
        if attempts > 0:
            extra = " ".join(profile.get("preferred_subjects", []))
            query = f"{query} {extra}".strip()
        k = 20 + (attempts * 10)
        books = retrieve_books({**profile, "query": query}, vectorstore, k=k)
        existing = state.get("candidates", [])
        seen = {b["title"].lower() for b in existing}
        merged = existing + [b for b in books if b["title"].lower() not in seen]
        return {**state, "candidates": merged, "retrieval_attempts": attempts + 1}

    def node_ranking(state):
        shortlist, needs_more = rank_and_filter(state["candidates"], state["profile"])
        return {**state, "shortlist": shortlist, "needs_more": needs_more}

    def node_explanation(state):
        if not state["shortlist"]:
            response = (
                "I'm sorry, I couldn't find any books on that topic in the BUE library. "
                "Could you try a different topic or broaden your search?"
            )
            return {**state, "response": response}
        response = generate_explanations(state["shortlist"], state["profile"])
        return {**state, "response": response}

    def route_after_ranking(state):
        if state["needs_more"] and state["retrieval_attempts"] < 3:
            return "retrieval"
        return "explanation"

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

    return graph, handle_followup


if "messages" not in st.session_state:
    st.session_state.messages = []
if "shortlist" not in st.session_state:
    st.session_state.shortlist = []
if "profile" not in st.session_state:
    st.session_state.profile = {}
if "lg_history" not in st.session_state:
    st.session_state.lg_history = []


def render_message(msg: dict):
    role = msg["role"]
    content = msg["content"]
    if role == "user":
        st.markdown(
            f"""
        <div class="chat-row user">
            <div class="avatar user">U</div>
            <div class="bubble user">{content}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
        <div class="chat-row bot">
            <div class="avatar bot">📚</div>
            <div class="bubble bot">{content}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )


with st.sidebar:
    st.markdown(
        f"""
    <div style="text-align:center; padding: 1rem 0 0.5rem 0;">
        <div style="font-family:'Playfair Display',serif; font-size:1.1rem;
                    font-weight:700; color:{text}; letter-spacing:0.02em;">
            📚 BUE Library
        </div>
        <div style="font-size:0.7rem; color:{subtext}; text-transform:uppercase;
                    letter-spacing:0.1em; margin-top:0.2rem;">
            AI Book Assistant
        </div>
    </div>
    <hr style="border-color:{border}; margin: 0.75rem 0;">
    """,
        unsafe_allow_html=True,
    )

    if st.button("🔄 New conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.shortlist = []
        st.session_state.profile = {}
        st.session_state.lg_history = []
        st.rerun()

    st.markdown(
        f"""
    <div style="font-size:0.72rem; text-transform:uppercase; letter-spacing:0.1em;
                color:{subtext}; margin: 1rem 0 0.5rem 0;">
        Chat History
    </div>
    """,
        unsafe_allow_html=True,
    )

    user_msgs = [m for m in st.session_state.messages if m["role"] == "user"]
    if not user_msgs:
        st.markdown(
            f"<div style='font-size:0.8rem; color:{subtext};'>No history yet.</div>",
            unsafe_allow_html=True,
        )
    for msg in user_msgs:
        st.markdown(
            f"<div class='hist-item'>💬 {msg['content'][:45]}{'…' if len(msg['content']) > 45 else ''}</div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
    <hr style="border-color:{border}; margin: 1rem 0 0.5rem 0;">
    <div style="font-size:0.7rem; color:{subtext}; line-height:1.6;">
        Powered by LangGraph · FAISS · Groq LLaMA<br>
        <a href="https://koha.bue.edu.eg:8081" target="_blank"
           style="color:{accent}; text-decoration:none;">
            🔗 BUE Library Catalogue
        </a>
    </div>
    """,
        unsafe_allow_html=True,
    )


st.markdown(
    """
<div class="bue-header">
    <div>
        <h1>Library Book Assistant</h1>
        <span>The British University in Egypt</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

for msg in st.session_state.messages:
    render_message(msg)

if not st.session_state.messages:
    st.markdown(
        f"""
    <div class="chat-row bot">
        <div class="avatar bot">📚</div>
        <div class="bubble bot">
            Hello! I'm your BUE Library assistant. Tell me what topics you're interested in
            and I'll find the best books from our catalogue for you.<br><br>
            <em style="color:{subtext}; font-size:0.85rem;">
                Try: "I'm looking for books on machine learning" or "something about ancient Egypt"
            </em>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

user_input = st.chat_input("What are you looking for?")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    render_message({"role": "user", "content": user_input})

    thinking_placeholder = st.empty()
    thinking_placeholder.markdown(
        """
    <div class="chat-row bot">
        <div class="avatar bot">📚</div>
        <div class="bubble bot">
            <div class="thinking"><span></span><span></span><span></span></div>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    graph, handle_followup = load_pipeline()

    if st.session_state.shortlist:
        response, restart = handle_followup(
            user_input,
            st.session_state.shortlist,
            st.session_state.profile,
            st.session_state.lg_history,
        )
        thinking_placeholder.empty()
        if restart:
            st.session_state.shortlist = []
            st.session_state.profile = {}
    else:
        result = graph.invoke(
            {
                "user_input": user_input,
                "profile": {},
                "candidates": [],
                "shortlist": [],
                "response": "",
                "history": st.session_state.lg_history,
                "needs_more": False,
                "retrieval_attempts": 0,
            }
        )
        thinking_placeholder.empty()
        st.session_state.shortlist = result["shortlist"]
        st.session_state.profile = result["profile"]
        response = result["response"]

    st.session_state.messages.append({"role": "assistant", "content": response})
    render_message({"role": "assistant", "content": response})
    st.rerun()
