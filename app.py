
import streamlit as st
import time, os, requests, base64, re, sqlite3, hashlib
from io import BytesIO
from src.brain import build_brain_from_docs, load_saved_brain
from src.memory import init_db, load_chat, save_chat, clear_memory
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

st.set_page_config(page_title="NeuroDocs AI", page_icon="🧠", layout="wide")

# API KEY SETUP
SECRET_KEY = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""

if "manual_key" not in st.session_state:
    st.session_state.manual_key = ""

GROQ_KEY = st.session_state.manual_key.strip() if st.session_state.manual_key.strip() else SECRET_KEY

if not GROQ_KEY:
    GROQ_KEY = os.environ.get("GROQ_API_KEY", "")


# USER DATABASE
def get_user_db():
    conn = sqlite3.connect("users.db", check_same_thread=False)
    conn.execute("CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, pin TEXT)")
    return conn

user_db = get_user_db()


# VOICE CLEANER
def clean_for_voice(text):
    text = re.sub(r'[\U00010000-\U0010ffff]', '', text)
    text = re.sub(r'[^A-Za-z0-9\s.,?!]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text[:1200]


# AI PROMPT BUILDER
def build_prompt(question, mode, detail, lang, extra, bot_mode, context=""):
    detail_map = {
        1: "Answer in 1 line",
        2: "Answer in short",
        3: "Answer in detail",
        4: "Answer in very detail with example",
        5: "Answer like a full chapter with headings"
    }

    lang_map = {
        "English": "Answer in English",
        "Simple English": "Answer in very simple English"
    }

    detail_text = detail_map.get(detail, "Answer in detail")
    lang_text = lang_map.get(lang, "Answer in English")

    if bot_mode == "LLM Bot":
        return (
            "You are NeuroDocs AI, a professional tutor. "
            "Explain clearly with examples. Do not use emojis. "
            "Use only plain text and numbers. "
            + "Style: " + mode
            + ". Detail: " + detail_text
            + ". Language: " + lang_text
            + ". " + extra
            + " Question: " + question
        )

    return (
        "You are NeuroDocs AI RAG assistant. "
        "Answer ONLY from Context. If not found, say Not found in your document. "
        "Explain fully. Do not use emojis. "
        + "Style: " + mode
        + ". Detail: " + detail_text
        + ". Language: " + lang_text
        + ". " + extra
        + " Context: " + context
        + " Question: " + question
    )


# VOICE TRANSCRIPTION
def transcribe_voice(audio_bytes, groq_key):
    try:
        if not groq_key:
            return ""

        files = {
            "file": ("voice.wav", audio_bytes, "audio/wav")
        }
        data = {
            "model": "whisper-large-v3",
            "language": "en"
        }
        headers = {
            "Authorization": f"Bearer {groq_key}"
        }

        r = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers=headers,
            files=files,
            data=data,
            timeout=30
        )

        if r.status_code == 200:
            return r.json().get("text", "")

        return ""

    except Exception:
        return ""


# GROQ LLM CALL
def call_groq_llm(
    prompt,
    groq_key,
    model_name="openai/gpt-oss-120b",
    temperature=0.7
):
    try:
        if not groq_key:
            return (
                "API Key not found. Please add GROQ_API_KEY "
                "in Secrets or type your key manually in Sidebar."
            )

        headers = {
            "Authorization": f"Bearer {groq_key}",
            "Content-Type": "application/json"
        }

        data = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": 2000
        }

        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            json=data,
            timeout=90
        )

        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"]

        if "120b" in model_name:
            data["model"] = "openai/gpt-oss-20b"

            r2 = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json=data,
                timeout=90
            )

            if r2.status_code == 200:
                return r2.json()["choices"][0]["message"]["content"]

        return "Model is busy. Please try again or select GPT-OSS-20B from Sidebar."

    except Exception as e:
        return "Error: " + str(e)[:200]


# TEXT TO SPEECH
def speak_text_fast(text, lang_code="en"):
    try:
        from gtts import gTTS

        clean = clean_for_voice(text)

        if not clean:
            return None

        tts = gTTS(text=clean, lang=lang_code, slow=False)
        buf = BytesIO()
        tts.write_to_fp(buf)
        buf.seek(0)

        return buf.read()

    except Exception:
        return None


# AUDIO PLAYER
def autoplay_audio(audio_bytes):
    b64 = base64.b64encode(audio_bytes).decode()

    st.markdown(
        "<audio autoplay='true'><source src='data:audio/mp3;base64,"
        + b64
        + "' type='audio/mp3'></audio>",
        unsafe_allow_html=True
    )


# NEURODOCS DESIGN SYSTEM
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Sora:wght@600;700;800&display=swap');

.stApp {
    background: #020814 !important;
    color: #EAF6FF !important;
    font-family: 'Inter', sans-serif;
}

header[data-testid="stHeader"] {
    background: #020814 !important;
    border-bottom: 2px solid #00CFFF !important;
}

h1, h2, h3 {
    color: white !important;
    font-family: 'Sora', sans-serif;
    font-weight: 800 !important;
}

p, span, label {
    color: #CDE8FF !important;
}

.block-container {
    padding-top: 48px !important;
    max-width: 1080px !important;
    padding-left: 12px !important;
    padding-right: 12px !important;
}

div[data-testid="stHorizontalBlock"] {
    display: flex !important;
    flex-wrap: nowrap !important;
    gap: 6px !important;
    width: 100% !important;
    background: #081A3D !important;
    border: 1.5px solid #7CD8FF !important;
    border-radius: 18px !important;
    padding: 6px !important;
}

div[data-testid="stColumn"] {
    flex: 1 1 0% !important;
    min-width: 0px !important;
    max-width: none !important;
    padding: 0px !important;
}

div[data-testid="stColumn"] > div {
    width: 100% !important;
}

.stButton>button {
    background: #0A1E4D !important;
    color: #CDE8FF !important;
    font-weight: 700 !important;
    border-radius: 12px !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    padding: 13px 2px !important;
    font-size: 13px !important;
    min-height: 48px !important;
    width: 100% !important;
    white-space: nowrap !important;
}

.stButton>button:hover {
    background: #123A7A !important;
    border-color: #7CD8FF !important;
    color: white !important;
}

.stButton>button[kind="primary"] {
    background: linear-gradient(135deg, #0033CC, #0055FF, #00CFFF) !important;
    color: white !important;
    border: 1px solid #B8ECFF !important;
}

.top-bar {
    background: linear-gradient(135deg, #002A7A, #0033CC, #0055FF) !important;
    border: 1.5px solid #7CD8FF !important;
    border-radius: 22px !important;
    padding: 22px !important;
    margin-bottom: 16px !important;
}

.top-bar h1 {
    font-size: 32px !important;
    margin: 0px !important;
}

.top-bar p {
    font-size: 13px !important;
    color: #D6EFFF !important;
}

.hero-card, .card, .card-blue, .card-sky,
.challenge-card, .latest-box {
    background: #081A3D !important;
    border: 1.5px solid #7CD8FF !important;
    border-radius: 18px !important;
    padding: 18px !important;
    margin-bottom: 16px !important;
    line-height: 1.7 !important;
}

.card-planner {
    background: #062A18 !important;
    border: 1.5px solid #7DFFB8 !important;
    border-radius: 18px !important;
    padding: 18px !important;
    margin-bottom: 16px !important;
}

.card-pdf {
    background: #0A1E4D !important;
    border: 1.5px solid #FFD08A !important;
    border-radius: 18px !important;
    padding: 18px !important;
}

.card-study {
    background: #062A22 !important;
    border: 1.5px solid #7DFFD4 !important;
    border-radius: 18px !important;
    padding: 18px !important;
}

.card-pink, .card-video {
    background: #2A0A1E !important;
    border: 1.5px solid #FFB8D8 !important;
    border-radius: 18px !important;
    padding: 18px !important;
}

.card-orange {
    background: #2A1500 !important;
    border: 1.5px solid #FFC08A !important;
    border-radius: 18px !important;
    padding: 18px !important;
}

.card-red {
    background: #2A0808 !important;
    border: 1.5px solid #FF6B6B !important;
    border-radius: 18px !important;
    padding: 18px !important;
}

.tool-new, .tool-new-green {
    background: #0F2A24 !important;
    border: 1.5px solid #7DFFD4 !important;
    border-radius: 16px !important;
    padding: 16px !important;
    margin-bottom: 12px !important;
}

.tool-new-pink {
    background: #2A0A1E !important;
    border: 1.5px solid #FFB8D8 !important;
    border-radius: 16px !important;
    padding: 16px !important;
    margin-bottom: 12px !important;
}

.tool-new-orange {
    background: #2A1500 !important;
    border: 1.5px solid #FFC08A !important;
    border-radius: 16px !important;
    padding: 16px !important;
    margin-bottom: 12px !important;
}

.tool-new-red {
    background: #2A0808 !important;
    border: 1.5px solid #FFB8B8 !important;
    border-radius: 16px !important;
    padding: 16px !important;
    margin-bottom: 12px !important;
}

.tip-box {
    background: #0A1E4D !important;
    border: 1.5px solid #7CD8FF !important;
    border-left: 6px solid #00CFFF !important;
    border-radius: 12px !important;
    padding: 14px !important;
    margin-bottom: 16px !important;
}

.section-title {
    font-size: 18px !important;
    font-weight: 800 !important;
    color: white !important;
    margin: 22px 0px 10px 0px !important;
}

.section-sub {
    font-size: 12px !important;
    color: #8FC8FF !important;
    margin-bottom: 14px !important;
}

.stTextInput>div>div>input,
.stTextArea>div>div>textarea {
    background: #081A3D !important;
    color: white !important;
    border-radius: 13px !important;
    border: 1.5px solid #7CD8FF !important;
}

[data-testid="stSidebar"] {
    background: #020814 !important;
    border-right: 1.5px solid #7CD8FF;
}

.chat-user {
    max-width: 85% !important;
    margin-left: auto !important;
    padding: 12px 14px !important;
    border-radius: 18px 18px 4px 18px !important;
    background: #0A1E4D !important;
    border: 1.5px solid #7CD8FF !important;
    color: white !important;
}

.chat-ai {
    max-width: 92% !important;
    margin-right: auto !important;
    padding: 14px !important;
    border-radius: 18px 18px 18px 4px !important;
    background: #081A3D !important;
    border: 1.5px solid #7CD8FF !important;
}

.chat-label {
    font-size: 9px !important;
    font-weight: 800 !important;
    color: #00CFFF !important;
    margin-bottom: 6px !important;
}

.login-box {
    background: #081A3D !important;
    border: 1.5px solid #7CD8FF !important;
    border-radius: 24px !important;
    padding: 28px 20px !important;
    text-align: center !important;
}

.login-box h1 {
    font-size: 36px !important;
}

.login-box p {
    color: #B8DCFF !important;
}

.stats-row {
    display: flex !important;
    gap: 8px !important;
    margin-bottom: 14px !important;
}

.stat-card {
    flex: 1 !important;
    background: #0A1E4D !important;
    border: 1.5px solid #7CD8FF !important;
    border-radius: 14px !important;
    padding: 12px 2px !important;
    text-align: center !important;
}

.stat-card b {
    display: block !important;
    font-size: 18px !important;
    color: white !important;
}

.stat-card span {
    font-size: 10px !important;
    color: #8FC8FF !important;
}

.latest-box {
    max-width: 96% !important;
}
</style>
""", unsafe_allow_html=True)




if "chat" not in st.session_state:
    init_db()
    st.session_state.chat = load_chat()

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = load_saved_brain()

if "doc_name" not in st.session_state:
    st.session_state.doc_name = "No Document"

if "bot_mode" not in st.session_state:
    st.session_state.bot_mode = "LLM Bot"

if "model_name" not in st.session_state:
    st.session_state.model_name = "openai/gpt-oss-120b"

if "user" not in st.session_state:
    st.session_state.user = None

# Guest access state
if "is_guest" not in st.session_state:
    st.session_state.is_guest = False

if "chat_sessions" not in st.session_state:
    st.session_state.chat_sessions = []

if "current_session_idx" not in st.session_state:
    st.session_state.current_session_idx = None

if "analytics" not in st.session_state:
    st.session_state.analytics = {
        "questions": 0,
        "quizzes": 0,
        "notes": 0,
        "summaries": 0,
        "streak": 1,
        "xp": 0
    }

if "voice_on" not in st.session_state:
    st.session_state.voice_on = True

if "goal" not in st.session_state:
    st.session_state.goal = "Top in Exam"

if "favourites" not in st.session_state:
    st.session_state.favourites = []

if "selected_video" not in st.session_state:
    st.session_state.selected_video = ""

if "last_answer" not in st.session_state:
    st.session_state.last_answer = ""

if "current_page" not in st.session_state:
    st.session_state.current_page = "Chat"

if "tool_topic" not in st.session_state:
    st.session_state.tool_topic = ""

if "mode" not in st.session_state:
    st.session_state.mode = "Simple Explain"

if "detail" not in st.session_state:
    st.session_state.detail = 3

if "lang" not in st.session_state:
    st.session_state.lang = "Simple English"

if "temperature" not in st.session_state:
    st.session_state.temperature = 0.7

if "search_history" not in st.session_state:
    st.session_state.search_history = []

if "pending_q" not in st.session_state:
    st.session_state.pending_q = ""

if "planner_days" not in st.session_state:
    st.session_state.planner_days = 7

if "planner_hours" not in st.session_state:
    st.session_state.planner_hours = 2

if "quick_pick" not in st.session_state:
    st.session_state.quick_pick = "📚 Learn"

if "chat_act" not in st.session_state:
    st.session_state.chat_act = "📤 Send"

if "brain_sel" not in st.session_state:
    st.session_state.brain_sel = "🤖 LLM"

if "nav_sel" not in st.session_state:
    st.session_state.nav_sel = "💬 Chat"


# FIX OLD SESSION VALUES
if st.session_state.get("brain_sel") in ["LLM", "RAG"]:
    st.session_state.brain_sel = (
        "🤖 LLM" if st.session_state.brain_sel == "LLM" else "📄 RAG"
    )

if st.session_state.get("nav_sel") in ["Chat", "Tools", "PDF", "Videos"]:
    nav_fix = {
        "Chat": "💬 Chat",
        "Tools": "🛠️ Tools",
        "PDF": "📄 PDF",
        "Videos": "🎥 Videos"
    }
    st.session_state.nav_sel = nav_fix[st.session_state.nav_sel]

if st.session_state.get("quick_pick") in ["Learn", "Practice", "Plan"]:
    quick_fix = {
        "Learn": "📚 Learn",
        "Practice": "✍️ Practice",
        "Plan": "📅 Plan"
    }
    st.session_state.quick_pick = quick_fix[st.session_state.quick_pick]

if st.session_state.get("chat_act") in ["Send", "Listen"]:
    st.session_state.chat_act = (
        "📤 Send" if st.session_state.chat_act == "Send" else "🔊 Listen"
    )


# SAVE CURRENT CHAT SESSION
def save_current_session():
    if st.session_state.chat:
        title = (
            st.session_state.chat[0]["content"][:35]
            if st.session_state.chat
            else "New Chat"
        )

        if (
            st.session_state.current_session_idx is not None
            and st.session_state.current_session_idx
            < len(st.session_state.chat_sessions)
        ):
            st.session_state.chat_sessions[
                st.session_state.current_session_idx
            ] = {
                "title": title,
                "messages": list(st.session_state.chat)
            }
        else:
            st.session_state.chat_sessions.append({
                "title": title,
                "messages": list(st.session_state.chat)
            })

            st.session_state.current_session_idx = (
                len(st.session_state.chat_sessions) - 1
            )


# ASK AI
def ask_ai(
    question,
    mode=None,
    detail=None,
    lang=None,
    extra="",
    bot_mode=None,
    context=""
):
    if mode is None:
        mode = st.session_state.mode

    if detail is None:
        detail = st.session_state.detail

    if lang is None:
        lang = st.session_state.lang

    if bot_mode is None:
        bot_mode = st.session_state.bot_mode

    prompt = build_prompt(
        question,
        mode,
        detail,
        lang,
        extra,
        bot_mode,
        context
    )

    return call_groq_llm(
        prompt,
        GROQ_KEY,
        st.session_state.model_name,
        st.session_state.temperature
    )


# NAVIGATION HELPERS
def set_pending(question):
    st.session_state.pending_q = question
    st.session_state.current_page = "Chat"
    st.session_state.bot_mode = "LLM Bot"
    st.session_state.brain_sel = "🤖 LLM"
    st.session_state.nav_sel = "💬 Chat"
    st.rerun()


def switch_to_llm():
    st.session_state.bot_mode = "LLM Bot"
    st.session_state.current_page = "Chat"
    st.session_state.brain_sel = "🤖 LLM"
    st.session_state.nav_sel = "💬 Chat"
    st.rerun()


def switch_to_rag():
    st.session_state.bot_mode = "RAG Bot (PDF)"
    st.session_state.current_page = "PDF Chat"
    st.session_state.brain_sel = "📄 RAG"
    st.session_state.nav_sel = "📄 PDF"
    st.rerun()


# SEGMENTED BUTTONS
def seg_box(key, options):
    current = st.session_state.get(key, options[0])

    if current not in options:
        current = options[0]
        st.session_state[key] = current

    cols = st.columns(len(options), gap="small")

    for col, opt in zip(cols, options):
        with col:
            if st.button(
                opt,
                key=f"{key}_btn_{opt}",
                type="primary" if opt == current else "secondary",
                use_container_width=True
            ):
                st.session_state[key] = opt
                st.rerun()

    return st.session_state.get(key, options[0])




def show_chat():
    st.markdown("### Chat")
    st.caption("Your message on right, AI answer on left.")

    if not st.session_state.chat:
        st.markdown(
            "<div class='card'><p>No chat yet. Ask a question above.</p>"
            "<p>Try: Teach Me Gen AI / Teach Me Python</p></div>",
            unsafe_allow_html=True
        )
        return

    chat = st.session_state.chat

    for i in range(len(chat)-1, -1, -2):
        ai_msg = chat[i] if chat[i]["role"] == "assistant" else None
        user_msg = (
            chat[i-1]
            if i-1 >= 0 and chat[i-1]["role"] == "user"
            else None
        )

        if ai_msg is None and chat[i]["role"] == "user":
            st.markdown(
                f"<div class='chat-user'><div class='chat-label'>YOU</div>"
                f"{chat[i]['content']}</div>",
                unsafe_allow_html=True
            )
            st.markdown(
                "<div class='chat-ai'><div class='chat-label'>"
                "NEURODOCS AI</div>Thinking...</div>",
                unsafe_allow_html=True
            )
            continue

        if user_msg:
            st.markdown(
                f"<div class='chat-user'><div class='chat-label'>YOU</div>"
                f"{user_msg['content']}</div>",
                unsafe_allow_html=True
            )

        if ai_msg:
            if i == len(chat)-1:
                st.markdown(
                    f"<div class='latest-box'><div class='chat-label'>"
                    f"NEURODOCS AI - LATEST</div>{ai_msg['content']}</div>",
                    unsafe_allow_html=True
                )

                act = seg_box(
                    f"chat_act_{i}",
                    ["Copy", "Favourite", "Listen"]
                )

                if act == "Copy":
                    st.toast("Long press on answer to copy.")

                if act == "Favourite":
                    if st.button("Save to Favourites", key=f"fav_btn_{i}"):
                        st.session_state.favourites.append(
                            ai_msg["content"][:100]
                        )
                        st.success("Saved!")

                if act == "Listen":
                    if st.button("Play Voice", key=f"listen_btn_{i}"):
                        audio_bytes = speak_text_fast(ai_msg["content"])
                        if audio_bytes:
                            autoplay_audio(audio_bytes)

            else:
                st.markdown(
                    f"<div class='chat-ai'><div class='chat-label'>"
                    f"NEURODOCS AI</div>{ai_msg['content']}</div>",
                    unsafe_allow_html=True
                )


# PROCESS PENDING QUESTION
if st.session_state.pending_q and st.session_state.user:
    q_to_ask = st.session_state.pending_q
    st.session_state.pending_q = ""

    if q_to_ask not in st.session_state.search_history:
        st.session_state.search_history.insert(0, q_to_ask)

    st.session_state.chat.append({
        "role": "user",
        "content": q_to_ask
    })

    with st.spinner("Thinking..."):
        ans = ask_ai(q_to_ask)

    st.session_state.chat.append({
        "role": "assistant",
        "content": ans
    })

    st.session_state.last_answer = ans
    st.session_state.analytics["questions"] += 1
    st.session_state.analytics["xp"] += 5
    st.session_state.current_page = "Chat"
    st.rerun()


# LOGIN SCREEN
if not st.session_state.user:

    st.markdown("""
    <div class="login-box">
        <h1>🧠 NeuroDocs AI</h1>
        <p>
            Learn Anything, From Anywhere<br>
            Your Personal AI Study Buddy
        </p>
        <p>
            Unlimited Questions • YouTube Summary • PDF Chat
            • Mock Test • Flashcards • Study Plan
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    # GUEST ACCESS
    st.markdown(
        "<div class='card-sky'><h3>🚀 Try NeuroDocs instantly</h3>"
        "<p>No account required. Enter as a guest and explore the app.</p>"
        "</div>",
        unsafe_allow_html=True
    )

    if st.button(
        "Continue as Guest →",
        key="guest_entry_btn",
        use_container_width=True,
        type="primary"
    ):
        st.session_state.user = "Guest"
        st.session_state.is_guest = True
        st.session_state.goal = "Explore NeuroDocs"
        st.rerun()

    st.markdown("<p style='text-align:center'>— OR LOGIN —</p>",
                unsafe_allow_html=True)

    st.markdown(
        "<div class='card'><h2>Welcome Back</h2>"
        "<p>Login to continue your study journey. "
        "New here? The same form creates your account.</p></div>",
        unsafe_allow_html=True
    )

    name = st.text_input(
        "Your Name",
        placeholder="e.g. Viraj",
        key="login_name_input"
    )

    pin = st.text_input(
        "Create Any Password",
        type="password",
        placeholder="Enter your password",
        key="login_pin_input"
    )

    goal_pick = st.selectbox(
        "Your Goal",
        [
            "Top in Exam",
            "Learn Coding",
            "Board Exam",
            "Competitive Exam",
            "Learn English",
            "Become Gen AI Engineer"
        ],
        key="login_goal_select"
    )

    if st.button(
        "Login or Signup - It is FREE",
        key="login_signup_btn_main",
        use_container_width=True
    ):
        if name.strip() and len(pin.strip()) >= 1:
            hashed = hashlib.sha256(
                pin.strip().encode()
            ).hexdigest()

            row = user_db.execute(
                "SELECT * FROM users WHERE name=?",
                (name.strip(),)
            ).fetchone()

            if row:
                if row[1] == hashed:
                    st.session_state.user = name.strip()
                    st.session_state.is_guest = False
                    st.session_state.goal = goal_pick
                    st.rerun()
                else:
                    st.error(
                        "Wrong Password. Enter the correct password "
                        "or use a new name."
                    )
            else:
                user_db.execute(
                    "INSERT INTO users VALUES (?,?)",
                    (name.strip(), hashed)
                )
                user_db.commit()

                st.session_state.user = name.strip()
                st.session_state.is_guest = False
                st.session_state.goal = goal_pick
                st.success("Account Created. Welcome!")
                st.rerun()
        else:
            st.warning("Please enter your Name and Password.")

    if GROQ_KEY:
        st.success("API Key Active - Ready to Use")
    else:
        st.warning(
            "API Key not found. Add it in Secrets or use Sidebar Manual Key."
        )

    st.markdown("""
    <div class="card-sky">
        <h2>What You Get</h2>
        <p>
            Unlimited Questions<br>
            YouTube Summary<br>
            PDF Chat with RAG<br>
            Mock Test + Timer<br>
            7-Day Study Plan<br>
            Flashcards<br>
            Previous Chats Saved<br>
            Daily Goal + XP Points
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.stop()


# DASHBOARD
level = "Beginner"
xp = st.session_state.analytics["xp"]

if xp >= 100:
    level = "Advanced"
elif xp >= 50:
    level = "Intermediate"
elif xp >= 20:
    level = "Learning"

xp_percent = min(int((xp % 100) / 100 * 100), 100)

welcome_label = (
    "Guest" if st.session_state.get("is_guest", False)
    else st.session_state.user
)

st.markdown(
    f"<div class='top-bar'><div><h1>🧠 NeuroDocs AI</h1>"
    f"<p>Welcome, <b>{welcome_label}</b> 👋<br>"
    f"Level: {level} • Goal: {st.session_state.goal}</p>"
    f"</div></div>",
    unsafe_allow_html=True
)

focus_list = [
    "Gen AI Roadmap - Day 1: Python Basics",
    "Python - Variables and Loops",
    "LLM - What is LLM?",
    "RAG - How PDF Chat Works",
    "Interview Prep - Top 5 Questions"
]

focus_today = focus_list[
    st.session_state.analytics["questions"] % len(focus_list)
]

quotes = [
    "Small steps every day make a big future.",
    "Consistency beats motivation.",
    "Learn today, lead tomorrow.",
    "Your future is built today."
]

quote_today = quotes[
    st.session_state.analytics["questions"] % len(quotes)
]

st.markdown(
    f"<div class='hero-card'><b>🎯 Today's Focus</b><br>"
    f"{focus_today}<br><br>"
    f"<span style='font-size:12px;color:#D6F0FF'>"
    f"Goal: {st.session_state.goal}<br>"
    f"XP: {xp} | Streak: {st.session_state.analytics['streak']} day"
    f" | Level: {level}</span><br><br>"
    f"<i>\"{quote_today}\"</i></div>",
    unsafe_allow_html=True
)

a_real = st.session_state.analytics

st.markdown(
    "<div class='stats-row'>"
    "<div class='stat-card'><b>" + str(a_real["questions"]) +
    "</b><span>Questions</span></div>"
    "<div class='stat-card'><b>" + str(a_real["quizzes"]) +
    "</b><span>Quizzes</span></div>"
    "<div class='stat-card'><b>" + str(a_real["streak"]) +
    "d</span></div>"
    "<div class='stat-card'><b>" + str(a_real["xp"]) +
    "</b><span>XP</span></div></div>",
    unsafe_allow_html=True
)

st.progress(xp_percent / 100)
st.caption(f"XP Progress: {xp} / 100 - {xp_percent}% to next level")

st.session_state.quick_pick = seg_box(
    "quick_pick",
    ["📚 Learn", "✍️ Practice", "📅 Plan"]
)

if st.session_state.quick_pick == "📚 Learn":
    st.markdown(
        "<div class='card-sky'><b>Learn Now</b><br>"
        "Pick a trending question below in Chat and start.<br>"
        "Easy and fast.</div>",
        unsafe_allow_html=True
    )

if st.session_state.quick_pick == "✍️ Practice":
    st.markdown(
        "<div class='card-pink'><b>Practice Now</b><br>"
        "Go to Tools - Study - Start Quiz.<br>"
        "Test yourself daily.</div>",
        unsafe_allow_html=True
    )

if st.session_state.quick_pick == "📅 Plan":
    st.markdown(
        "<div class='card-planner'><b>Plan Now</b><br>"
        "Go to Tools - Planner - Make My Study Plan.<br>"
        "Plan your week.</div>",
        unsafe_allow_html=True
    )

challenges = [
    "What is Python? Explain in 3 lines.",
    "What is Gen AI? Give 2 examples.",
    "What is RAG? Explain simply.",
    "What is LLM? Explain simply."
]

day_chal = challenges[
    a_real["questions"] % len(challenges)
]

st.markdown(
    f"<div class='challenge-card'><b>🔥 Daily Challenge</b><br>"
    f"{day_chal}<br><br>"
    f"<span style='font-size:12px;opacity:0.8'>"
    f"Complete it and get +10 XP</span></div>",
    unsafe_allow_html=True
)

if st.button("Take Daily Challenge", key="daily_chal_btn"):
    set_pending(
        day_chal +
        " This is my daily challenge, give answer and give me next challenge also."
    )



with st.sidebar:
    st.markdown("## 🧠 NeuroDocs Settings")
    st.markdown(f"Welcome, **{st.session_state.user}**")

    if st.session_state.get("is_guest", False):
        st.caption("Guest session — chat history is temporary.")

    if st.button("Logout", key="logout_btn_main"):
        save_current_session()
        st.session_state.user = None
        st.session_state.is_guest = False
        st.rerun()

    st.divider()
    st.markdown("### 🔑 API Status")

    if GROQ_KEY:
        st.success("API Key Active")
    else:
        st.warning("API Key Missing")

    manual = st.text_input(
        "Manual Groq API Key",
        type="password",
        value=st.session_state.manual_key,
        key="manual_key_input_sidebar",
        placeholder="Paste your Groq key"
    )

    if manual != st.session_state.manual_key:
        st.session_state.manual_key = manual
        st.rerun()

    if st.button("Use Secret Key Again"):
        st.session_state.manual_key = ""
        st.rerun()

    st.markdown("[Get Groq API Key](https://console.groq.com)")

    st.divider()
    st.markdown("### ⚙️ AI Settings")

    model_pick = seg_box("sidebar_model", ["120B", "20B"])

    st.session_state.model_name = (
        "openai/gpt-oss-120b"
        if model_pick == "120B"
        else "openai/gpt-oss-20b"
    )

    st.session_state.mode = st.selectbox(
        "Answer Style",
        ["Simple Explain", "Story Mode", "Exam Mode", "Funny Mode"],
        key="sidebar_style_select"
    )

    st.session_state.detail = st.slider(
        "Answer Detail",
        1, 5,
        st.session_state.detail,
        key="sidebar_detail_slider"
    )

    st.session_state.lang = st.selectbox(
        "Language",
        ["Simple English", "English"],
        key="sidebar_lang_select"
    )

    st.session_state.temperature = st.slider(
        "Creativity",
        0.0, 1.0,
        st.session_state.temperature,
        step=0.1,
        key="sidebar_temp_slider"
    )

    st.session_state.voice_on = st.checkbox(
        "Voice Answer Enabled",
        value=st.session_state.voice_on,
        key="sidebar_voice_toggle"
    )

    st.divider()
    st.markdown("### 🔎 Search History")

    if not st.session_state.search_history:
        st.caption("No searches yet.")
    else:
        for i, h in enumerate(st.session_state.search_history[:5]):
            if st.button(h[:30], key=f"hist_{i}"):
                set_pending(h)

    if st.button("Clear Search History"):
        st.session_state.search_history = []
        st.rerun()

    st.divider()
    st.markdown("### 🎯 My Daily Goal")
    st.write(st.session_state.goal)

    daily_done = st.slider(
        "Today's Progress",
        0, 100,
        20,
        key="daily_slider_main"
    )
    st.progress(daily_done / 100)

    st.divider()
    st.markdown("### ⭐ Favourites")

    if not st.session_state.favourites:
        st.caption("No saved answers yet.")
    else:
        for i, fav in enumerate(st.session_state.favourites[:5]):
            st.caption(f"{i+1}. {fav[:70]}")

    st.divider()
    st.markdown("### 💬 Chat History")

    if st.button("＋ New Chat", use_container_width=True):
        save_current_session()
        st.session_state.chat = []
        st.session_state.current_session_idx = None
        st.session_state.last_answer = ""
        st.session_state.current_page = "Chat"
        st.session_state.bot_mode = "LLM Bot"
        st.session_state.brain_sel = "🤖 LLM"
        st.session_state.nav_sel = "💬 Chat"
        st.rerun()

    for idx, sess in enumerate(st.session_state.chat_sessions):
        if st.button(sess["title"][:28], key=f"open_{idx}"):
            st.session_state.chat = list(sess["messages"])
            st.session_state.current_session_idx = idx
            st.session_state.current_page = "Chat"
            st.session_state.bot_mode = "LLM Bot"
            st.rerun()

        if st.button("Delete", key=f"del_{idx}"):
            del st.session_state.chat_sessions[idx]
            st.rerun()




st.markdown("### 🧠 Choose Your AI Brain")

brain_pick = seg_box(
    "brain_sel",
    ["🤖 LLM", "📄 RAG"]
)

if brain_pick == "🤖 LLM":
    st.session_state.bot_mode = "LLM Bot"

if brain_pick == "📄 RAG":
    st.session_state.bot_mode = "RAG Bot (PDF)"




st.markdown("### 🧭 Navigation")

nav_pick = seg_box(
    "nav_sel",
    ["💬 Chat", "🛠️ Tools", "📄 PDF", "🎥 Videos"]
)

page_map = {
    "💬 Chat": "Chat",
    "🛠️ Tools": "Tools",
    "📄 PDF": "PDF Chat",
    "🎥 Videos": "Videos"
}

target_page = page_map.get(nav_pick, "Chat")

if target_page != st.session_state.current_page:
    st.session_state.current_page = target_page

    if target_page == "PDF Chat":
        st.session_state.bot_mode = "RAG Bot (PDF)"
        st.session_state.brain_sel = "📄 RAG"
    elif target_page == "Chat":
        st.session_state.bot_mode = "LLM Bot"
        st.session_state.brain_sel = "🤖 LLM"

    st.rerun()

st.markdown(
    f"<div class='tip-box'>"
    f"<b>Current Page:</b> {st.session_state.current_page}<br>"
    f"<b>Active Brain:</b> {st.session_state.bot_mode}"
    f"</div>",
    unsafe_allow_html=True
)




if st.session_state.current_page == "Chat":

    st.markdown(
        "<div class='section-title'>🔥 Trending Questions</div>"
        "<div class='section-sub'>Choose a topic and start learning.</div>",
        unsafe_allow_html=True
    )

    trending = [
        "Teach me Gen AI from zero to advanced - full roadmap",
        "How to become a Gen AI Engineer?",
        "Teach me Python from zero - Day 1 to Day 7 plan",
        "How to learn AI in 30 days?",
        "What is ChatGPT and LLM? Simple example",
        "Teach me JavaScript from zero",
        "How to get a job in AI?",
        "What is RAG? Simple example",
        "Teach me Machine Learning from zero"
    ]

    trend_pick = st.selectbox(
        "Pick a trending question",
        trending,
        key="trending_select_main"
    )

    if st.button("Ask This Question", type="primary"):
        set_pending(trend_pick)

    st.divider()

    st.markdown("### 💬 Chat and Speak")

    st.markdown(
        "<div class='card-blue'>"
        "<b>Ask NeuroDocs AI</b><br>"
        "Type a question or use your microphone."
        "</div>",
        unsafe_allow_html=True
    )

    user_q = st.text_input(
        "Ask anything...",
        placeholder="Teach me Gen AI...",
        key="main_chat_input_main"
    )

    audio = st.audio_input(
        "🎙️ Speak your question",
        key="mic_main_input_fixed"
    )

    if audio is not None:
        audio_bytes = audio.read()

        if audio_bytes and len(audio_bytes) > 100:
            with st.spinner("Transcribing your voice..."):
                voice_text = transcribe_voice(audio_bytes, GROQ_KEY)

            if voice_text:
                st.success(f"You said: {voice_text}")
                set_pending(voice_text)
            else:
                st.warning("Voice not understood. Try again.")

    if st.button(
        "📤 Send Question",
        key="send_chat_btn_main",
        type="primary",
        use_container_width=True
    ):
        if user_q.strip():
            set_pending(user_q.strip())
        else:
            st.warning("Write a question first.")

    if st.button("🔊 Listen to Last Answer"):
        if st.session_state.last_answer:
            audio_bytes = speak_text_fast(
                st.session_state.last_answer
            )
            if audio_bytes:
                autoplay_audio(audio_bytes)
        else:
            st.info("Ask a question first.")

    st.divider()
    show_chat()




if st.session_state.current_page == "Tools":

    st.markdown(
        "<div class='section-title'>🛠️ NeuroDocs Tools</div>"
        "<div class='section-sub'>Your AI-powered learning workspace.</div>",
        unsafe_allow_html=True
    )

    topic = st.text_input(
        "Enter Topic",
        placeholder="Python, GenAI, Machine Learning...",
        key="tool_topic_input_main"
    )

    st.session_state.tool_topic = topic

    topic_value = topic.strip() or "Gen AI"

    # STUDY TOOLS
    st.markdown("### 1. 📚 Study Tools")

    st.markdown(
        "<div class='card-study'>"
        "<b>Learn, Test and Remember</b><br>"
        "Create notes, quizzes, flashcards and mind maps."
        "</div>",
        unsafe_allow_html=True
    )

    study_tools = [
        ("📝 Make Quiz", "Make 5 MCQs on {topic} with 4 options and answers."),
        ("📒 Make Notes", "Make exam notes on {topic} with headings and examples."),
        ("🃏 Flashcards", "Make 8 flashcards on {topic} in question and answer format."),
        ("🌳 Mind Map", "Create a detailed tree-style mind map for {topic}."),
        ("👨‍🏫 Teach Me", "Teach me {topic} from zero with simple examples."),
        ("⏱️ Mock Test", "Create a 5-question mock test on {topic} with answers.")
    ]

    for i, (label, prompt) in enumerate(study_tools):
        st.markdown(
            f"<div class='tool-new'><b>{label}</b><br>"
            f"<span>AI-powered study assistant</span></div>",
            unsafe_allow_html=True
        )

        if st.button(label, key=f"study_tool_{i}"):
            set_pending(prompt.format(topic=topic_value))

    # SUMMARY TOOLS
    st.markdown("### 2. ✨ Summary Tools")

    summary_tools = [
        ("📄 Make Summary", "Summarize {topic} in 10 clear points."),
        ("💻 Code Explainer", "Explain {topic} with code examples step by step.")
    ]

    for i, (label, prompt) in enumerate(summary_tools):
        st.markdown(
            f"<div class='tool-new-pink'><b>{label}</b><br>"
            f"<span>Save time and understand faster.</span></div>",
            unsafe_allow_html=True
        )

        if st.button(label, key=f"summary_tool_{i}"):
            set_pending(prompt.format(topic=topic_value))

    # YOUTUBE TOOL
    st.markdown("### 3. ▶️ YouTube Tools")

    yt_link = st.text_input(
        "Paste YouTube link",
        placeholder="https://youtube.com/watch?v=...",
        key="yt_link_input_main"
    )

    if st.button("YouTube Summary + Quiz + Notes"):
        if yt_link.strip():
            set_pending(
                f"Summarize this YouTube video: {yt_link}. "
                "Give a summary, 5 MCQs and revision notes."
            )
        else:
            st.warning("Paste a YouTube link first.")

    # CAREER TOOLS
    st.markdown("### 4. 💼 Career Tools")

    career_tools = [
        ("🎤 Interview Questions", "Make 10 interview questions and answers about {topic}."),
        ("🚀 Project Ideas", "Give 5 portfolio project ideas about {topic} with steps."),
        ("📋 Resume Builder", "Create a professional fresher resume template for {topic}."),
        ("✍️ Grammar Fixer", "Explain and correct this sentence about {topic}."),
        ("📝 Essay Writer", "Write a simple 200-word essay about {topic}."),
        ("🎯 Career Counselor", "Create a career roadmap for someone interested in {topic}.")
    ]

    for i, (label, prompt) in enumerate(career_tools):
        st.markdown(
            f"<div class='tool-new-orange'><b>{label}</b><br>"
            f"<span>Practical AI career assistant.</span></div>",
            unsafe_allow_html=True
        )

        if st.button(label, key=f"career_tool_{i}"):
            set_pending(prompt.format(topic=topic_value))

    # STUDY PLANNER
    st.markdown("### 5. 📅 Study Planner")

    days = st.selectbox(
        "Plan Duration",
        [3, 7, 14, 30],
        index=1,
        key="planner_days_select"
    )

    hours = st.selectbox(
        "Hours Per Day",
        [1, 2, 3, 4],
        index=1,
        key="planner_hours_select"
    )

    planner_goal = st.text_input(
        "Your Study Goal",
        placeholder="Learn Python, prepare for exams...",
        key="planner_goal_input"
    )

    if st.button("📅 Generate Study Plan", type="primary"):
        goal = planner_goal.strip() or topic_value

        set_pending(
            f"Create a {days}-day study plan for {goal}. "
            f"I can study {hours} hours daily. "
            "Include daily tasks, revision and tests."
        )



# PDF CHAT PAGE
if st.session_state.current_page == "PDF Chat":

    st.markdown("## 📄 NeuroDocs PDF Intelligence")

    st.markdown("""
    <div class="card-pdf">
        <h3>🧠 Chat with Your Documents</h3>
        <p>Upload a PDF, build its knowledge base and ask questions.
        RAG retrieves relevant document information before answering.</p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_pdf = st.file_uploader(
        "Upload your PDF",
        type=["pdf"],
        key="neurodocs_pdf_upload"
    )

    if uploaded_pdf:
        if st.button("⚡ Process PDF", type="primary"):
            with st.spinner("Reading and processing your document..."):
                try:
                    os.makedirs("temp_uploads", exist_ok=True)
                    pdf_path = os.path.join(
                        "temp_uploads",
                        uploaded_pdf.name
                    )

                    with open(pdf_path, "wb") as f:
                        f.write(uploaded_pdf.getbuffer())

                    loader = PyPDFLoader(pdf_path)
                    documents = loader.load()

                    if documents:
                        st.session_state.vectorstore = (
                            build_brain_from_docs(documents)
                        )
                        st.session_state.doc_name = uploaded_pdf.name
                        st.success(
                            f"Successfully processed {len(documents)} pages!"
                        )
                    else:
                        st.error("No readable pages found.")

                except Exception as e:
                    st.error(f"PDF processing failed: {e}")

    if st.session_state.get("vectorstore") is not None:

        st.success(
            f"Active Document: {st.session_state.doc_name}"
        )

        rag_question = st.text_input(
            "Ask something from your PDF",
            placeholder="Explain chapter 1...",
            key="rag_question_input"
        )

        if st.button(
            "🔍 Ask PDF",
            key="rag_ask_button",
            type="primary"
        ):
            if rag_question.strip():
                try:
                    brain = st.session_state.vectorstore

                    if hasattr(brain, "similarity_search"):
                        docs = brain.similarity_search(
                            rag_question,
                            k=4
                        )
                    else:
                        docs = brain.invoke(rag_question)

                    context = "\n\n".join(
                        [
                            d.page_content
                            if hasattr(d, "page_content")
                            else str(d)
                            for d in docs
                        ]
                    )

                    prompt = build_prompt(
                        rag_question,
                        st.session_state.mode,
                        st.session_state.detail,
                        st.session_state.lang,
                        "",
                        "RAG Bot (PDF)",
                        context
                    )

                    with st.spinner("Searching your PDF and answering..."):
                        answer = call_groq_llm(
                            prompt,
                            GROQ_KEY,
                            st.session_state.model_name,
                            st.session_state.temperature
                        )

                    st.markdown("### 🤖 NeuroDocs Answer")
                    st.markdown(
                        f"<div class='card-blue'>{answer}</div>",
                        unsafe_allow_html=True
                    )

                    st.session_state.analytics["questions"] += 1
                    st.session_state.analytics["xp"] += 5

                except Exception as e:
                    st.error(f"RAG error: {e}")

    else:
        st.info("Upload a PDF and process it to activate RAG Chat.")



if st.session_state.current_page == "Videos":

    st.markdown("## 🎥 Video Learning Studio")

    st.markdown("""
    <div class="card-video">
        <h3>Learn Through Videos</h3>
        <p>Find useful learning videos and ask NeuroDocs AI
        to create notes, summaries and quizzes.</p>
    </div>
    """, unsafe_allow_html=True)

    video_topic = st.text_input(
        "What do you want to learn?",
        placeholder="Python, AI, RAG, Mathematics...",
        key="video_topic_input"
    )

    if st.button("🔎 Find Learning Videos"):
        if video_topic.strip():
            st.markdown(
                "[Search YouTube Videos](https://www.youtube.com/results?search_query="
                + requests.utils.quote(video_topic.strip())
                + ")"
            )
        else:
            st.warning("Enter a topic first.")

    st.divider()

    video_url = st.text_input(
        "Paste a YouTube video URL",
        placeholder="https://www.youtube.com/watch?v=...",
        key="video_url_input"
    )

    video_action = st.selectbox(
        "Choose what AI should prepare",
        [
            "Video Summary",
            "Study Notes",
            "Quiz",
            "Key Concepts",
            "Revision Sheet"
        ],
        key="video_action_select"
    )

    if st.button("✨ Generate Learning Material"):
        if video_url.strip():
            set_pending(
                f"I am studying using this YouTube video: {video_url}. "
                f"Prepare {video_action}. "
                "If you cannot access the video content, "
                "tell me honestly and ask for its transcript."
            )
        else:
            st.warning("Paste a video URL first.")

    st.markdown("""
    <div class="tip-box">
        <b>Important:</b> A video URL alone does not guarantee that
        its transcript is accessible. Upload or paste a transcript
        when you need an accurate video summary.
    </div>
    """, unsafe_allow_html=True)



if st.session_state.current_page == "Marks Analyzer":

    st.markdown("## 📊 Marks Analyzer")

    st.markdown("""
    <div class="card-blue">
        <h3>Understand Your Academic Performance</h3>
        <p>Enter your subject-wise marks to calculate your percentage,
        compare subjects and identify areas for improvement.</p>
    </div>
    """, unsafe_allow_html=True)

    if "marks_data" not in st.session_state:
        st.session_state.marks_data = {}

    number_of_subjects = st.number_input(
        "Number of Subjects",
        min_value=1,
        max_value=15,
        value=5,
        step=1,
        key="marks_subject_count"
    )

    subjects = []

    st.markdown("### Enter Your Marks")

    for i in range(int(number_of_subjects)):

        col1, col2, col3 = st.columns([2, 1, 1])

        with col1:
            subject = st.text_input(
                f"Subject {i+1}",
                value=f"Subject {i+1}",
                key=f"marks_subject_{i}"
            )

        with col2:
            obtained = st.number_input(
                "Obtained",
                min_value=0.0,
                max_value=100.0,
                value=80.0,
                step=1.0,
                key=f"marks_obtained_{i}"
            )

        with col3:
            maximum = st.number_input(
                "Out of",
                min_value=1.0,
                max_value=1000.0,
                value=100.0,
                step=1.0,
                key=f"marks_maximum_{i}"
            )

        if obtained <= maximum and subject.strip():
            subjects.append({
                "Subject": subject.strip(),
                "Obtained": obtained,
                "Maximum": maximum,
                "Percentage": obtained / maximum * 100
            })

    if st.button(
        "📈 Analyze My Marks",
        type="primary",
        use_container_width=True
    ):

        if subjects:
            st.session_state.marks_data = {
                "subjects": subjects
            }
            st.success("Your marks have been analyzed!")

        else:
            st.warning("Enter at least one valid subject.")

    if st.session_state.marks_data:

        import pandas as pd

        marks_df = pd.DataFrame(
            st.session_state.marks_data["subjects"]
        )

        total_obtained = marks_df["Obtained"].sum()
        total_maximum = marks_df["Maximum"].sum()

        overall_percentage = (
            total_obtained / total_maximum * 100
            if total_maximum > 0
            else 0
        )

        best_subject = marks_df.loc[
            marks_df["Percentage"].idxmax(),
            "Subject"
        ]

        weakest_subject = marks_df.loc[
            marks_df["Percentage"].idxmin(),
            "Subject"
        ]

        st.divider()
        st.markdown("### 📌 Performance Overview")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Overall Percentage",
            f"{overall_percentage:.2f}%"
        )

        c2.metric(
            "Best Subject",
            best_subject
        )

        c3.metric(
            "Needs More Practice",
            weakest_subject
        )

        st.divider()
        st.markdown("### 📊 Subject Performance Graph")

        chart_df = marks_df.set_index("Subject")[
            ["Percentage"]
        ]

        st.bar_chart(
            chart_df,
            y="Percentage",
            height=350
        )

        st.markdown("### 📋 Detailed Marks")

        display_df = marks_df[
            ["Subject", "Obtained", "Maximum", "Percentage"]
        ].copy()

        display_df["Percentage"] = (
            display_df["Percentage"].round(2).astype(str) + "%"
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### 💡 AI Performance Analysis")

        if st.button("🤖 Analyze My Performance with AI"):

            marks_context = marks_df.to_string(index=False)

            prompt = (
                "Analyze this student's academic performance. "
                "Identify strengths, subjects that need more practice, "
                "and give a realistic improvement plan. "
                "Do not make assumptions about the student. "
                "Marks:\n"
                + marks_context
                + f"\nOverall percentage: {overall_percentage:.2f}%"
            )

            with st.spinner("Analyzing your performance..."):
                analysis = call_groq_llm(
                    prompt,
                    GROQ_KEY,
                    st.session_state.model_name,
                    0.4
                )

            st.markdown(
                f"<div class='card-planner'>{analysis}</div>",
                unsafe_allow_html=True
            )



st.markdown("---")

st.markdown("""
<div style="text-align:center;padding:20px;">
    <h3>🧠 NeuroDocs AI</h3>
    <p>Learn Smarter. Understand Deeper. Grow Faster.</p>
    <p style="font-size:11px;color:#8FC8FF;">
        AI-powered learning workspace
    </p>
</div>
""", unsafe_allow_html=True)

