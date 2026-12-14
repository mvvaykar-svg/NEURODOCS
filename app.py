import os
import re
import sqlite3
import hashlib
import html
import secrets
import base64
from io import BytesIO
from datetime import date, datetime

import pandas as pd
import requests
import streamlit as st

# Optional project modules: the original NeuroDocs RAG implementation is retained.
try:
    from src.brain import build_brain_from_docs, load_saved_brain
except Exception:
    build_brain_from_docs = None
    load_saved_brain = lambda: None

try:
    from src.memory import init_db, load_chat, save_chat, clear_memory
except Exception:
    def init_db(): pass
    def load_chat(): return []
    def save_chat(*args, **kwargs): pass
    def clear_memory(*args, **kwargs): pass

try:
    from langchain_community.document_loaders import PyPDFLoader
except Exception:
    PyPDFLoader = None


# ---------------------------------------------------------------------
# App configuration and design system
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="NeuroDocs — Your learning workspace",
    page_icon="N",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --canvas: #F6F3EC;
  --paper: #FFFEFA;
  --ink: #20211F;
  --muted: #777970;
  --line: #D4CDBF;
  --orange: #D96C3B;
  --orange-soft: #F8E9E0;
  --green: #557565;
  --green-soft: #E9F0EA;
  --shadow: 0 8px 30px rgba(45, 39, 28, .045);
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: var(--canvas); color: var(--ink); }
header[data-testid="stHeader"] { background: rgba(246,243,236,.88); }
.block-container { max-width: 1440px; padding-top: 2.2rem; padding-bottom: 4rem; }
h1,h2,h3,h4 { font-family: 'Manrope', sans-serif !important; color: var(--ink) !important; letter-spacing: -.045em; }
h1 { font-size: clamp(2rem, 4vw, 3.15rem) !important; font-weight: 800 !important; line-height: 1.08 !important; }
h2 { font-size: 1.65rem !important; font-weight: 800 !important; }
h3 { font-size: 1.15rem !important; font-weight: 750 !important; }
p, label, .stMarkdown { color: var(--ink); }
small, .muted { color: var(--muted) !important; }
[data-testid="stSidebar"] { background: #F0EDE5; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] > div { padding-top: 1.5rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--muted); }
.stButton > button, .stDownloadButton > button {
  border-radius: 10px; border: 1px solid #D8D3C8; background: var(--paper);
  color: var(--ink); font-weight: 650; min-height: 2.65rem;
  transition: all .18s ease; box-shadow: none;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: var(--orange); color: var(--orange); background: #fffaf6;
}
.stButton > button[kind="primary"], .stFormSubmitButton > button {
  background: var(--ink); color: white; border: 1px solid var(--ink);
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button:hover {
  background: var(--orange); border-color: var(--orange); color: white;
}
.stTextInput input, .stTextArea textarea, .stNumberInput input, .stDateInput input {
  background: var(--paper) !important; border: 1px solid #DED9CE !important;
  border-radius: 9px !important; color: var(--ink) !important;
}
.stSelectbox [data-baseweb="select"] > div {
  background: var(--paper); border-color: #DED9CE; border-radius: 9px;
}
.stProgress > div > div { background: var(--orange); }
hr { border-color: var(--line); }
div[data-testid="stMetric"] {
  background: var(--paper); border: 1px solid var(--line); border-radius: 13px;
  padding: 16px 18px; box-shadow: var(--shadow);
}
div[data-testid="stMetricLabel"] { color: var(--muted); }
div[data-testid="stMetricValue"] { color: var(--ink); font-family: 'Manrope'; }
div[data-testid="stForm"] {
  background: #FFFEFA; border: 1.5px solid #BEB5A5; border-radius: 14px;
  padding: 18px; box-shadow: 0 5px 18px rgba(45,39,28,.06);
}
[data-testid="stAlert"] { border-radius: 10px !important; border: 1px solid #B94B42 !important; }
[data-testid="stAlert"] p, [data-testid="stAlert"] div { color: #651F1B !important; }
[data-testid="stAlert"][kind="error"] { background: #FCE9E6 !important; }
div[data-testid="stFileUploader"] {
  background: var(--paper); border: 1px dashed #CFC8B9; border-radius: 12px; padding: 12px;
}
.nd-brand { font: 800 1.35rem 'Manrope'; letter-spacing: -.06em; color: var(--ink); }
.nd-brand span { color: var(--orange); }
.nd-kicker { color: var(--orange); text-transform: uppercase; letter-spacing: .13em; font-size: .7rem; font-weight: 800; }
.nd-hero {
  background: #EEE9DF; border: 1.5px solid #C9C1B3; border-radius: 18px;
  padding: clamp(22px, 4vw, 42px); box-shadow: 0 5px 18px rgba(45,39,28,.055); margin: 8px 0 22px;
}
.nd-hero p { color: var(--muted); max-width: 650px; line-height: 1.7; }
.nd-panel {
  background: var(--paper); border: 1px solid var(--line); border-radius: 14px;
  padding: 20px; box-shadow: var(--shadow); margin-bottom: 14px;
}
.nd-panel-soft {
  background: #F1EEE6; border: 1px solid var(--line); border-radius: 14px;
  padding: 18px; margin-bottom: 14px;
}
.nd-label { color: var(--muted); font-size: .78rem; font-weight: 650; letter-spacing: .02em; }
.nd-value { color: var(--ink); font: 800 1.8rem 'Manrope'; letter-spacing: -.06em; }
.nd-note { color: var(--muted); font-size: .86rem; line-height: 1.6; }
.nd-tag {
  display: inline-block; background: var(--orange-soft); color: #A64F2B;
  border-radius: 99px; padding: 5px 10px; font-size: .72rem; font-weight: 750;
}
.nd-chat-user {
  background: #EEEAE1; border: 1px solid #E3DED3; border-radius: 14px 14px 3px 14px;
  padding: 13px 16px; margin: 12px 0 8px auto; max-width: 86%; line-height: 1.65;
}
.nd-chat-ai {
  background: var(--paper); border: 1px solid var(--line); border-radius: 14px 14px 14px 3px;
  padding: 15px 17px; margin: 8px auto 14px 0; max-width: 94%; line-height: 1.7;
}
.nd-chat-label { font-size: .66rem; letter-spacing: .12em; font-weight: 800; color: var(--orange); margin-bottom: 5px; }
.nd-footer { color: #99968D; font-size: .75rem; text-align: center; padding-top: 28px; }
[data-testid="stTabs"] button { font-weight: 650; }
@media (max-width: 700px) {
  .block-container { padding: 1.1rem 1rem 3rem; }
  .nd-hero { padding: 22px 18px; }
  .nd-panel { padding: 16px; }
  div[data-testid="stForm"] { padding: 14px; border-width: 2px; }
  .nd-hero { background: #EAE4D8; border-color: #BEB5A5; box-shadow: none; padding: 18px 16px; margin: 4px 0 12px; }
  .nd-hero h1 { font-size: clamp(1.7rem, 8vw, 2.2rem) !important; line-height: 1.12 !important; }
  .nd-hero p { font-size: .94rem; line-height: 1.55; margin-bottom: 12px; }
  .block-container { max-width: 100%; }
}
</style>
""", unsafe_allow_html=True)

def db():
    conn = sqlite3.connect("neurodocs_data.db", check_same_thread=False)
    conn.execute("""CREATE TABLE IF NOT EXISTS users (
        username TEXT PRIMARY KEY, password_hash TEXT NOT NULL, created_at TEXT NOT NULL
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS marks (
        id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL,
        exam TEXT NOT NULL, subject TEXT NOT NULL, score REAL NOT NULL,
        maximum REAL NOT NULL, exam_date TEXT NOT NULL, created_at TEXT NOT NULL
    )""")
    conn.commit()
    return conn

conn = db()
SECRET_KEY = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
if not SECRET_KEY:
    SECRET_KEY = os.environ.get("GROQ_API_KEY", "")

def password_hash(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 180000).hex()
    return f"{salt}${digest}"

def verify_password(password, stored):
    try:
        salt, digest = stored.split("$", 1)
        return secrets.compare_digest(password_hash(password, salt).split("$", 1)[1], digest)
    except Exception:
        return False

def get_marks(username):
    if st.session_state.get("is_guest"):
        frame = pd.DataFrame(st.session_state.get("guest_marks", []), columns=["exam", "subject", "score", "maximum", "exam_date"])
    else:
        frame = pd.read_sql_query(
        "SELECT exam, subject, score, maximum, exam_date FROM marks WHERE username=? ORDER BY exam_date, id",
        conn, params=(username,)
        )
    if not frame.empty:
        frame["percentage"] = (frame["score"] / frame["maximum"] * 100).round(1)
        frame["exam_date"] = pd.to_datetime(frame["exam_date"])
    return frame

def ask_groq(prompt, model="openai/gpt-oss-20b", temperature=0.5):
    key = st.session_state.get("manual_key", "").strip() or SECRET_KEY
    if not key:
        return "Groq API key is missing. Add GROQ_API_KEY in Streamlit Secrets or enter it in Settings."
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are NeuroDocs, a clear and practical learning assistant. Use headings, examples and concise explanations."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": 1800,
    }
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers, json=payload, timeout=75
        )
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        if model == "openai/gpt-oss-120b":
            payload["model"] = "openai/gpt-oss-20b"
            retry = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers, json=payload, timeout=75
            )
            if retry.status_code == 200:
                return retry.json()["choices"][0]["message"]["content"]
        return f"AI request failed ({response.status_code}). Check your API key or try again."
    except requests.RequestException as exc:
        return f"Connection error: {str(exc)[:180]}"

def set_page(page):
    st.session_state.page = page

def run_prompt(prompt):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.spinner("NeuroDocs is thinking…"):
        answer = ask_groq(prompt, st.session_state.model)
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.session_state.last_answer = answer

def panel_title(kicker, title, description=None):
    st.markdown(f"<div class='nd-kicker'>{kicker}</div><h1>{title}</h1>", unsafe_allow_html=True)
    if description:
        st.markdown(f"<p class='nd-note' style='margin-top:-8px;margin-bottom:22px'>{description}</p>", unsafe_allow_html=True)

def show_chat():
    for item in st.session_state.messages[-24:]:
        if item["role"] == "user":
            st.markdown(
                f"<div class='nd-chat-user'><div class='nd-chat-label'>YOU</div>{html.escape(item['content']).replace(chr(10), '<br>')}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='nd-chat-ai'><div class='nd-chat-label'>NEURODOCS AI</div>{html.escape(item['content']).replace(chr(10), '<br>')}</div>",
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------
defaults = {
    "user": None, "page": "Overview", "messages": [], "last_answer": "",
    "manual_key": "", "model": "openai/gpt-oss-20b", "temperature": 0.4,
    "vectorstore": None, "doc_name": "", "selected_video": "",
    "is_guest": False, "guest_marks": [],
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------
if not st.session_state.user:
    left, right = st.columns([1.1, 0.9], gap="large")
    with left:
        st.markdown("<div class='nd-brand'>neuro<span>docs</span>.</div>", unsafe_allow_html=True)
        st.markdown("<div class='nd-hero'><div class='nd-kicker'>YOUR PERSONAL LEARNING SPACE</div><h1>Make learning<br>feel less complicated.</h1><p>One calm workspace for understanding difficult topics, working with your notes, and seeing how your academic performance changes over time.</p><span class='nd-tag'>AI study companion</span></div>", unsafe_allow_html=True)
        st.markdown("<div class='nd-note'>Learn clearly. Practise deliberately. Track your progress.</div>", unsafe_allow_html=True)
    with right:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        tab_login, tab_signup = st.tabs(["Sign in", "Create account"])
        st.markdown("<div class='nd-note' style='margin:8px 0 10px'>Just exploring? You can enter without an account.</div>", unsafe_allow_html=True)
        if st.button("Continue as guest  →", key="guest_entry", use_container_width=True):
            st.session_state.user = "Guest"
            st.session_state.is_guest = True
            st.session_state.messages = []
            st.session_state.guest_marks = []
            st.rerun()
        with tab_login:
            with st.form("login_form"):
                login_name = st.text_input("Username")
                login_password = st.text_input("Password", type="password")
                login_submit = st.form_submit_button("Sign in", type="primary", use_container_width=True)
            if login_submit:
                row = conn.execute("SELECT password_hash FROM users WHERE username=?", (login_name.strip().lower(),)).fetchone()
                if row and verify_password(login_password, row[0]):
                    st.session_state.user = login_name.strip().lower()
                    st.session_state.is_guest = False
                    st.rerun()
                else:
                    st.error("Those sign-in details don't match an account.")
        with tab_signup:
            with st.form("signup_form"):
                new_name = st.text_input("Choose a username")
                new_password = st.text_input("Create a password", type="password")
                confirm_password = st.text_input("Confirm password", type="password")
                signup_submit = st.form_submit_button("Create my workspace", type="primary", use_container_width=True)
            if signup_submit:
                username = new_name.strip().lower()
                if len(username) < 3 or len(new_password) < 8:
                    st.error("Use a username with at least 3 characters and a password with at least 8.")
                elif new_password != confirm_password:
                    st.error("The passwords do not match.")
                elif conn.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
                    st.error("That username is already taken.")
                else:
                    conn.execute(
                        "INSERT INTO users VALUES (?, ?, ?)",
                        (username, password_hash(new_password), datetime.now().isoformat(timespec="seconds"))
                    )
                    conn.commit()
                    st.session_state.user = username
                    st.session_state.is_guest = False
                    st.success("Your workspace is ready.")
                    st.rerun()
    st.markdown("<div class='nd-footer'>NEURODOCS · A focused workspace for curious learners</div>", unsafe_allow_html=True)
    st.stop()
with st.sidebar:
    st.markdown("<div class='nd-brand'>neuro<span>docs.</span></div>", unsafe_allow_html=True)
    st.caption("YOUR LEARNING WORKSPACE")
    st.markdown("---")
    st.markdown("**WORKSPACE**")
    pages = {
        "Overview": "⌂  Overview",
        "AI tutor": "✳  AI tutor",
        "PDF workspace": "▤  PDF workspace",
        "Study tools": "▦  Study tools",
        "Marks intelligence": "↗  Marks intelligence",
        "Video library": "▷  Video library",
    }
    for page, label in pages.items():
        if st.button(label, key=f"nav_{page}", use_container_width=True,
                     type="primary" if st.session_state.page == page else "secondary"):
            set_page(page)
            st.rerun()
    st.markdown("---")
    st.markdown("**ACCOUNT**")
    st.caption("Guest session · not linked to an account" if st.session_state.get("is_guest") else f"Signed in as **{st.session_state.user}**")
    if st.session_state.get("is_guest"):
        st.info("Guest mode: your marks and chat stay in this browser session. Create an account to keep a personal workspace.")
    with st.expander("Settings"):
        st.session_state.model = st.selectbox(
            "AI model", ["openai/gpt-oss-20b", "openai/gpt-oss-120b"],
            index=0 if st.session_state.model.endswith("20b") else 1,
        )
        st.session_state.temperature = st.slider("Creativity", 0.0, 1.0, st.session_state.temperature, 0.1)
        st.session_state.manual_key = st.text_input(
            "Groq API key (optional)", type="password",
            value=st.session_state.manual_key, placeholder="gsk_…"
        )
        if SECRET_KEY or st.session_state.manual_key:
            st.success("API key available")
        else:
            st.info("Add a key to use AI features.")
        st.caption("A key entered here stays in this app session. For deployment, use Streamlit Secrets.")
    if st.button("Sign out", use_container_width=True):
        st.session_state.user = None
        st.session_state.is_guest = False
        st.session_state.guest_marks = []
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------
if st.session_state.page == "Overview":
    st.markdown("<div class='nd-kicker'>MONDAY–SUNDAY · YOUR STUDY DESK</div>", unsafe_allow_html=True)
    safe_name = html.escape(st.session_state.user.title())
    st.markdown(f"<h1>Good to have you here, {safe_name}.</h1>", unsafe_allow_html=True)
    st.markdown("<p class='nd-note'>A clear view of what you're learning and how you're progressing.</p>", unsafe_allow_html=True)

    marks = get_marks(st.session_state.user)
    overall = float(marks["score"].sum() / marks["maximum"].sum() * 100) if not marks.empty else 0
    subjects = int(marks["subject"].nunique()) if not marks.empty else 0
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Overall marks", f"{overall:.1f}%" if not marks.empty else "—")
    col2.metric("Subjects tracked", subjects)
    col3.metric("Assessments", int(marks["exam"].nunique()) if not marks.empty else 0)
    col4.metric("AI conversations", len(st.session_state.messages) // 2)

    st.markdown("<div class='nd-hero'><div class='nd-kicker'>YOUR LEARNING WORKSPACE</div><h1>Understand more.<br>Measure your progress.</h1><p>Ask your AI tutor, turn PDFs into searchable study material, build revision resources, and use your marks history to spot where to focus next.</p></div>", unsafe_allow_html=True)

    left, right = st.columns([1.2, 0.8], gap="large")
    with left:
        st.markdown("### Pick up where you left off")
        quick = [
            ("AI tutor", "Ask a question, explore a concept, or practise explaining it."),
            ("PDF workspace", "Upload course notes and ask questions grounded in your document."),
            ("Study tools", "Create revision notes, flashcards, quizzes, and study plans."),
            ("Marks intelligence", "Track subject performance and compare assessments over time."),
        ]
        for page, desc in quick:
            with st.container(border=True):
                c1, c2 = st.columns([4, 1])
                c1.markdown(f"**{page}**")
                c1.caption(desc)
                if c2.button("Open", key=f"quick_{page}"):
                    set_page(page)
                    st.rerun()
    with right:
        st.markdown("### Marks at a glance")
        if marks.empty:
            st.markdown("<div class='nd-panel'><div class='nd-kicker'>GET STARTED</div><h3>Your progress starts here.</h3><p class='nd-note'>Add your first assessment in Marks Intelligence. Your subject charts and trends will appear here.</p></div>", unsafe_allow_html=True)
            if st.button("Add your first marks", type="primary", use_container_width=True):
                set_page("Marks intelligence")
                st.rerun()
        else:
            latest = marks.sort_values("exam_date").groupby("subject", as_index=False).tail(1)
            chart_data = latest.set_index("subject")["percentage"].sort_values(ascending=False)
            st.bar_chart(chart_data, y_label="Percentage", height=260)
            st.caption("Latest recorded result for each subject.")
    st.markdown("<div class='nd-footer'>Small, consistent improvements add up.</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------
# AI tutor
# ---------------------------------------------------------------------
elif st.session_state.page == "AI tutor":
    panel_title("LEARN WITH AI", "Your AI tutor", "Ask questions, explore unfamiliar ideas, or get a step-by-step explanation.")
    with st.container(border=True):
        prompt_col, action_col = st.columns([5, 1])
        with prompt_col:
            question = st.text_input("What would you like to understand?", placeholder="e.g. Explain how RAG works with a simple example", label_visibility="collapsed", key="tutor_question")
        with action_col:
            send = st.button("Send ↗", type="primary", use_container_width=True)
        detail_col1, detail_col2 = st.columns([1, 1])
        with detail_col1:
            answer_style = st.selectbox("Explanation style", ["Simple and clear", "Exam-ready", "Step by step", "Deep dive"])
        with detail_col2:
            answer_language = st.selectbox("Language", ["Simple English", "English"])
        if send:
            if question.strip():
                run_prompt(f"Style: {answer_style}. Language: {answer_language}. Explain with useful examples. Question: {question.strip()}")
                st.rerun()
            else:
                st.warning("Write a question first.")
    st.markdown("### Try asking")
    prompts = [
        "Explain photosynthesis in simple language",
        "Teach me Python functions with examples",
        "Give me 5 practice questions on algebra",
    ]
    cols = st.columns(3)
    for i, suggestion in enumerate(prompts):
        if cols[i].button(suggestion, key=f"suggest_{i}", use_container_width=True):
            run_prompt(suggestion)
            st.rerun()
    st.markdown("### Conversation")
    if not st.session_state.messages:
        st.markdown("<div class='nd-panel'><div class='nd-kicker'>START A CONVERSATION</div><h3>Curiosity is a good place to begin.</h3><p class='nd-note'>Ask a question above. Your conversation will appear here.</p></div>", unsafe_allow_html=True)
    else:
        show_chat()
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.session_state.last_answer = ""
            st.rerun()

elif st.session_state.page == "PDF workspace":
    panel_title("YOUR DOCUMENTS", "PDF workspace", "Bring your notes into one place and ask questions using retrieval-augmented generation.")
    st.markdown("<div class='nd-panel'><div class='nd-kicker'>DOCUMENT WORKFLOW</div><h3>Upload → Index → Ask</h3><p class='nd-note'>Your PDF is split into searchable passages. NeuroDocs retrieves relevant passages to ground its answers in the document.</p></div>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Choose a PDF", type=["pdf"])
    if uploaded:
        st.caption(f"Selected: {uploaded.name} · {uploaded.size / 1024:.0f} KB")
        if st.button("Process document", type="primary"):
            if build_brain_from_docs is None or PyPDFLoader is None:
                st.error("The PDF/RAG dependencies are not installed. Check your project environment.")
            else:
                with st.spinner("Reading and indexing your PDF…"):
                    try:
                        with open("neurodocs_upload.pdf", "wb") as file:
                            file.write(uploaded.getvalue())
                        docs = PyPDFLoader("neurodocs_upload.pdf").load()
                        store = build_brain_from_docs(docs)
                        if store is not None:
                            st.session_state.vectorstore = store
                            st.session_state.doc_name = uploaded.name
                            st.success(f"{uploaded.name} is ready to search.")
                        else:
                            st.error("The document could not be indexed.")
                    except Exception as exc:
                        st.error(f"PDF processing failed: {str(exc)[:220]}")
    if st.session_state.doc_name:
        st.markdown(f"**Active document:** {st.session_state.doc_name}")
    pdf_question = st.text_input("Ask something about your document", placeholder="What are the three main ideas in chapter 2?")
    if st.button("Search document", type="primary"):
        if not st.session_state.vectorstore:
            st.warning("Process a PDF first.")
        elif not pdf_question.strip():
            st.warning("Enter a question first.")
        else:
            with st.spinner("Finding relevant passages…"):
                try:
                    passages = st.session_state.vectorstore.similarity_search(pdf_question, k=4)
                    context = "\n\n".join(
                        f"[Passage {i+1}] {doc.page_content[:1800]}" for i, doc in enumerate(passages)
                    )
                    answer = ask_groq(
                        "Answer ONLY using the document passages below. If the answer is not present, say so. "
                        f"Question: {pdf_question}\n\nDocument passages:\n{context}"
                    )
                    st.session_state.messages.append({"role": "user", "content": f"[PDF] {pdf_question}"})
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    st.session_state.last_answer = answer
                    st.rerun()
                except Exception as exc:
                    st.error(f"Search failed: {str(exc)[:220]}")
    if st.session_state.messages:
        st.markdown("### Recent answer")
        show_chat()


# ---------------------------------------------------------------------
# Study tools
# ---------------------------------------------------------------------
elif st.session_state.page == "Study tools":
    panel_title("STUDY TOOLKIT", "Make your next study session count", "Create focused learning material from a topic you are currently studying.")
    topic = st.text_input("Topic", placeholder="e.g. Chemical reactions, Python OOP, World War I")
    tab_notes, tab_flash, tab_quiz, tab_plan, tab_code = st.tabs(
        ["Notes", "Flashcards", "Quiz", "Study plan", "Code explainer"]
    )
    with tab_notes:
        st.markdown("### Revision notes")
        st.caption("Structured notes with definitions, examples, and key takeaways.")
        if st.button("Create revision notes", type="primary", key="make_notes"):
            if topic.strip():
                run_prompt(f"Create clear exam revision notes on {topic}. Include definitions, key points, examples and a short recap.")
                st.rerun()
            else:
                st.warning("Enter a topic first.")
    with tab_flash:
        st.markdown("### Flashcards")
        st.caption("Quick question-and-answer cards for active recall.")
        count = st.slider("Number of cards", 4, 16, 8)
        if st.button("Generate flashcards", type="primary"):
            if topic.strip():
                run_prompt(f"Create {count} useful flashcards on {topic}. Format each as FRONT (question) and BACK (answer).")
                st.rerun()
            else:
                st.warning("Enter a topic first.")
    with tab_quiz:
        st.markdown("### Knowledge check")
        quiz_count = st.select_slider("Questions", options=[5, 10, 15, 20], value=5)
        level = st.selectbox("Difficulty", ["Foundation", "Standard", "Challenging"])
        if st.button("Build my quiz", type="primary"):
            if topic.strip():
                run_prompt(f"Create {quiz_count} {level.lower()} multiple-choice questions on {topic}. Give four options per question and put the answer key at the end with short explanations.")
                st.rerun()
            else:
                st.warning("Enter a topic first.")
    with tab_plan:
        st.markdown("### Personal study plan")
        plan_col1, plan_col2 = st.columns(2)
        days = plan_col1.selectbox("Plan length", [3, 7, 14, 30], index=1)
        hours = plan_col2.selectbox("Hours per day", [0.5, 1, 1.5, 2, 3, 4], index=2)
        goal = st.text_input("What do you want to achieve?", placeholder="e.g. Prepare for Science exam")
        if st.button("Create study plan", type="primary"):
            run_prompt(f"Create a realistic {days}-day study plan for {goal or topic or 'my studies'}. I can study {hours} hours per day. Include daily tasks, breaks, revision and a checkpoint.")
            st.rerun()
    with tab_code:
        st.markdown("### Understand code")
        code = st.text_area("Paste code to explain", height=180, placeholder="Paste a Python snippet here…")
        if st.button("Explain this code", type="primary"):
            if code.strip():
                run_prompt("Explain this code line by line in beginner-friendly language. Point out what it does and any likely issues:\n\n" + code)
                st.rerun()
            else:
                st.warning("Paste some code first.")
    if st.session_state.messages:
        st.markdown("---")
        st.markdown("### Generated material")
        show_chat()

elif st.session_state.page == "Marks intelligence":
    panel_title("ACADEMIC ANALYTICS", "Marks intelligence", "Turn individual test scores into a clear picture of your academic progress.")
    marks = get_marks(st.session_state.user)

    with st.expander("＋ Add an assessment result", expanded=marks.empty):
        with st.form("add_marks_form", clear_on_submit=True):
            f1, f2 = st.columns(2)
            exam_name = f1.text_input("Assessment name", placeholder="e.g. Unit Test 2")
            subject_name = f2.text_input("Subject", placeholder="e.g. Mathematics")
            f3, f4, f5 = st.columns(3)
            score = f3.number_input("Marks obtained", min_value=0.0, max_value=1000.0, value=0.0, step=1.0)
            maximum = f4.number_input("Maximum marks", min_value=1.0, max_value=1000.0, value=100.0, step=1.0)
            exam_date = f5.date_input("Assessment date", value=date.today())
            add = st.form_submit_button("Save result", type="primary", use_container_width=True)
        if add:
            if not exam_name.strip() or not subject_name.strip():
                st.error("Add both an assessment name and a subject.")
            elif score > maximum:
                st.error("Marks obtained cannot exceed maximum marks.")
            else:
                if st.session_state.get("is_guest"):
                    st.session_state.guest_marks.append({
                        "exam": exam_name.strip(), "subject": subject_name.strip(),
                        "score": score, "maximum": maximum, "exam_date": exam_date.isoformat()
                    })
                else:
                    conn.execute(
                        "INSERT INTO marks (username, exam, subject, score, maximum, exam_date, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (st.session_state.user, exam_name.strip(), subject_name.strip(), score, maximum,
                         exam_date.isoformat(), datetime.now().isoformat(timespec="seconds"))
                    )
                    conn.commit()
                st.success("Assessment result saved for this session." if st.session_state.get("is_guest") else "Assessment result saved.")
                st.rerun()

    marks = get_marks(st.session_state.user)
    if marks.empty:
        st.markdown("<div class='nd-panel'><div class='nd-kicker'>NO RESULTS YET</div><h3>Your academic picture will appear here.</h3><p class='nd-note'>Add marks from your latest tests. NeuroDocs will calculate weighted percentages and build subject and assessment trends from the results you enter.</p></div>", unsafe_allow_html=True)
    else:
        total_score = marks["score"].sum()
        total_max = marks["maximum"].sum()
        overall_pct = total_score / total_max * 100 if total_max else 0
        subject_totals = marks.groupby("subject").agg({"score": "sum", "maximum": "sum"})
        subject_totals["Percentage"] = subject_totals["score"] / subject_totals["maximum"] * 100
        best_subject = subject_totals["Percentage"].idxmax() if not subject_totals.empty else "—"
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Weighted average", f"{overall_pct:.1f}%")
        k2.metric("Best subject", best_subject)
        k3.metric("Subjects", marks["subject"].nunique())
        k4.metric("Assessments", marks["exam"].nunique())

        st.markdown("### Performance overview")
        chart_tab1, chart_tab2, chart_tab3 = st.tabs(["Subject comparison", "Progress over time", "Assessment breakdown"])
        with chart_tab1:
            subject_stats = marks.groupby("subject").agg({"score": "sum", "maximum": "sum"})
            subject_stats["Percentage"] = (subject_stats["score"] / subject_stats["maximum"] * 100).round(1)
            subject_stats = subject_stats.sort_values("Percentage", ascending=False)
            st.bar_chart(subject_stats["Percentage"], y_label="Percentage", height=320)
            st.caption("Weighted subject percentage across all results entered.")
        with chart_tab2:
            trend = marks.groupby(["exam_date", "subject"], as_index=False).agg(
                score=("score", "sum"), maximum=("maximum", "sum")
            )
            trend["Percentage"] = trend["score"] / trend["maximum"] * 100
            pivot = trend.pivot_table(index="exam_date", columns="subject", values="Percentage", aggfunc="mean").sort_index()
            st.line_chart(pivot, y_label="Percentage", height=340)
            st.caption("Each line represents a subject. Add assessments on different dates to build a useful trend.")
        with chart_tab3:
            exam_stats = marks.groupby(["exam", "exam_date"], as_index=False).agg(
                score=("score", "sum"), maximum=("maximum", "sum")
            )
            exam_stats["Percentage"] = (exam_stats["score"] / exam_stats["maximum"] * 100).round(1)
            exam_stats = exam_stats.sort_values("exam_date")
            st.bar_chart(exam_stats.set_index("exam")["Percentage"], y_label="Percentage", height=300)

        st.markdown("### Subject insights")
        for _, row in subject_stats.iterrows():
            pct = float(row["Percentage"])
            label = "Strong area" if pct >= 85 else "On track" if pct >= 70 else "Needs attention"
            st.markdown(f"**{row.name}** · {pct:.1f}% · {label}")
            st.progress(max(0.0, min(1.0, pct / 100)))
        st.markdown("### Recorded results")
        display = marks[["exam_date", "exam", "subject", "score", "maximum", "percentage"]].copy()
        display["exam_date"] = display["exam_date"].dt.strftime("%d %b %Y")
        display.columns = ["Date", "Assessment", "Subject", "Score", "Out of", "Percentage"]
        st.dataframe(display.sort_values("Date", ascending=False), use_container_width=True, hide_index=True)
        csv = marks.to_csv(index=False).encode("utf-8")
        st.download_button("Download marks data (CSV)", csv, "neurodocs_marks.csv", "text/csv")
        with st.expander("Manage results"):
            if st.session_state.get("is_guest"):
                guest_rows = st.session_state.guest_marks
                guest_labels = [f"{r['exam']} · {r['subject']} · {r['exam_date']}" for r in guest_rows]
                if guest_labels:
                    selected_guest = st.selectbox("Select a result to delete", range(len(guest_labels)), format_func=lambda i: guest_labels[i])
                    if st.button("Delete selected result"):
                        st.session_state.guest_marks.pop(selected_guest)
                        st.rerun()
            else:
                result_ids = conn.execute(
                    "SELECT id, exam, subject, exam_date FROM marks WHERE username=? ORDER BY exam_date DESC",
                    (st.session_state.user,)
                ).fetchall()
                labels = {f"{r[1]} · {r[2]} · {r[3]}": r[0] for r in result_ids}
                if labels:
                    selected = st.selectbox("Select a result to delete", list(labels.keys()))
                    if st.button("Delete selected result"):
                        conn.execute("DELETE FROM marks WHERE id=? AND username=?", (labels[selected], st.session_state.user))
                        conn.commit()
                        st.rerun()
        st.markdown("<div class='nd-panel-soft'><b>How to read this analysis</b><p class='nd-note'>The weighted average uses total marks obtained divided by total maximum marks. Subject comparisons combine all saved results for that subject. Trends become more meaningful as you add results across multiple dates.</p></div>", unsafe_allow_html=True)

elif st.session_state.page == "Video library":
    panel_title("WATCH & LEARN", "Video library", "A small curated starting point. Open a lesson, then use the tutor to clarify anything.")
    videos = [
        {"title": "Neural networks, clearly explained", "topic": "AI foundations", "url": "https://www.youtube.com/watch?v=aircAruvnKk", "description": "A visual introduction to how neural networks learn."},
        {"title": "Python full course for beginners", "topic": "Python", "url": "https://www.youtube.com/watch?v=_uQrJ0TkZlc", "description": "A structured introduction to Python programming."},
        {"title": "Large language models explained", "topic": "Generative AI", "url": "https://www.youtube.com/watch?v=5sLYAQS9sWQ", "description": "Understand the ideas behind modern language models."},
    ]
    search = st.text_input("Search lessons", placeholder="Search by topic or title")
    filtered = [v for v in videos if search.lower() in (v["title"] + v["topic"]).lower()]
    for video in filtered:
        with st.container(border=True):
            st.markdown(f"**{video['title']}**")
            st.caption(video["topic"])
            st.write(video["description"])
            if st.button("Watch lesson", key="watch_" + video["title"]):
                st.session_state.selected_video = video["url"]
    if st.session_state.selected_video:
        st.video(st.session_state.selected_video)

st.markdown("<div class='nd-footer'>NEURODOCS · Learn with clarity. Track what matters.</div>", unsafe_allow_html=True)

