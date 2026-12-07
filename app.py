import streamlit as st
import time, os, requests, base64, re, sqlite3, hashlib
from io import BytesIO
from src.brain import build_brain_from_docs, load_saved_brain
from src.memory import init_db, load_chat, save_chat, clear_memory
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

st.set_page_config(page_title="NeuroDocs AI", page_icon="🧠", layout="wide")

SECRET_KEY = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
if "manual_key" not in st.session_state:
    st.session_state.manual_key = ""
GROQ_KEY = st.session_state.manual_key.strip() if st.session_state.manual_key.strip() else SECRET_KEY
if not GROQ_KEY:
    GROQ_KEY = os.environ.get("GROQ_API_KEY", "")

def get_user_db():
    conn = sqlite3.connect("users.db", check_same_thread=False)
    conn.execute("CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, pin TEXT)")
    return conn
user_db = get_user_db()

def clean_for_voice(text):
    text = re.sub(r'[\U00010000-\U0010ffff]', '', text)
    text = re.sub(r'[^A-Za-z0-9\s.,?!]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text[:1200]

def build_prompt(question, mode, detail, lang, extra, bot_mode, context=""):
    detail_map = {1: "Answer in 1 line", 2: "Answer in short", 3: "Answer in detail", 4: "Answer in very detail with example", 5: "Answer like a full chapter with headings"}
    lang_map = {"English": "Answer in English", "Simple English": "Answer in very simple English"}
    detail_text = detail_map.get(detail, "Answer in detail")
    lang_text = lang_map.get(lang, "Answer in English")
    if bot_mode == "LLM Bot":
        return "You are NeuroDocs AI, a professional tutor. Explain clearly with examples. Do not use emojis. Use only plain text and numbers. Style: " + mode + ". Detail: " + detail_text + ". Language: " + lang_text + ". " + extra + " Question: " + question
    else:
        return "You are NeuroDocs AI RAG assistant. Answer ONLY from Context. If not found, say Not found in your document. Explain fully. Do not use emojis. Style: " + mode + ". Detail: " + detail_text + ". Language: " + lang_text + ". " + extra + " Context: " + context + " Question: " + question

def transcribe_voice(audio_bytes, groq_key):
    try:
        if not groq_key:
            return ""
        files = {"file": ("voice.wav", audio_bytes, "audio/wav")}
        data = {"model": "whisper-large-v3", "language": "en"}
        headers = {"Authorization": f"Bearer {groq_key}"}
        r = requests.post("https://api.groq.com/openai/v1/audio/transcriptions", headers=headers, files=files, data=data, timeout=30)
        if r.status_code == 200:
            return r.json().get("text", "")
        return ""
    except:
        return ""

def call_groq_llm(prompt, groq_key, model_name="openai/gpt-oss-120b", temperature=0.7):
    try:
        if not groq_key:
            return "API Key not found. Please add GROQ_API_KEY in Secrets or type your key manually in Sidebar."
        headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
        data = {"model": model_name, "messages": [{"role": "user", "content": prompt}], "temperature": temperature, "max_tokens": 2000}
        r = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=data, timeout=90)
        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"]
        if "120b" in model_name:
            data["model"] = "openai/gpt-oss-20b"
            r2 = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=data, timeout=90)
            if r2.status_code == 200:
                return r2.json()["choices"][0]["message"]["content"]
        return "Model is busy. Please try again or select GPT-OSS-20B from Sidebar."
    except Exception as e:
        return "Error: " + str(e)[:200]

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
    except:
        return None

def autoplay_audio(audio_bytes):
    b64 = base64.b64encode(audio_bytes).decode()
    st.markdown("<audio autoplay='true'><source src='data:audio/mp3;base64," + b64 + "' type='audio/mp3'></audio>", unsafe_allow_html=True)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Sora:wght@600;700;800&display=swap');
.stApp { background: #020814 !important; color: #EAF6FF !important; font-family: 'Inter', sans-serif; }
header[data-testid="stHeader"] { background: #010A1F !important; border-bottom: 2px solid #00CFFF !important; }
h1,h2,h3 { color: white !important; font-family: 'Sora', sans-serif; font-weight: 800 !important; letter-spacing: -0.3px !important; }
p, span, label { color: #CDE8FF !important; }
.block-container { padding-top: 48px !important; max-width: 1080px !important; padding-left: 12px !important; padding-right: 12px !important; }
div[data-testid="stHorizontalBlock"] { display: flex !important; flex-wrap: nowrap !important; gap: 6px !important; width: 100% !important; background: #081A3D !important; border: 1.5px solid #7CD8FF !important; border-radius: 18px !important; padding: 6px !important; box-shadow: 0 8px 30px rgba(0,0,0,0.35) !important; }
div[data-testid="stColumn"] { flex: 1 1 0% !important; min-width: 0px !important; max-width: none !important; padding: 0px !important; }
div[data-testid="stColumn"] > div { width: 100% !important; }
.stButton>button { background: #0A2A6B !important; background-color: #0A1E4D !important; color: #CDE8FF !important; font-weight: 700 !important; border-radius: 12px !important; border: 1px solid rgba(255,255,255,0.08) !important; padding: 13px 2px !important; font-size: 13px !important; min-height: 48px !important; width: 100% !important; margin: 0px !important; white-space: nowrap !important; box-shadow: none !important; transition: 0.2s !important; }
.stButton>button:hover { background: #123A7A !important; border-color: #7CD8FF !important; color: white !important; }
.stButton>button[kind="primary"] { background: linear-gradient(135deg, #0033CC 0%, #0055FF 45%, #00CFFF 100%) !important; background-color: #0055FF !important; color: white !important; border: 1px solid #B8ECFF !important; box-shadow: 0 0 20px rgba(0,200,255,0.55) !important; }
div[data-testid="stVerticalBlock"] > div > div > div[data-testid="stButton"] > button { margin-bottom: 10px !important; margin-top: 4px !important; }
.top-bar { background: linear-gradient(135deg, #002A7A 0%, #0033CC 55%, #0055FF 100%) !important; border: 1.5px solid #7CD8FF !important; border-radius: 22px !important; padding: 22px !important; margin-bottom: 16px !important; box-shadow: 0 10px 35px rgba(0,80,255,0.35) !important; }
.top-bar h1 { font-size: 32px !important; margin: 0px !important; }
.top-bar p { font-size: 13px !important; margin: 8px 0px 0px 0px !important; color: #D6EFFF !important; line-height: 1.6 !important; }
.hero-card { background: #081A3D !important; border: 1.5px solid #7CD8FF !important; border-radius: 20px !important; padding: 20px !important; margin-bottom: 16px !important; line-height: 1.7 !important; box-shadow: 0 8px 30px rgba(0,0,0,0.3) !important; }
.card { background: #0A1E4D !important; border: 1.5px solid #7CD8FF !important; border-radius: 18px !important; padding: 18px !important; margin-bottom: 16px !important; line-height: 1.7 !important; }
.card-blue { background: #0A1E4D !important; border: 1.5px solid #7CD8FF !important; border-radius: 18px !important; padding: 18px !important; margin-bottom: 16px !important; line-height: 1.7 !important; }
.card-sky { background: #081A3D !important; border: 1.5px solid #00CFFF !important; border-radius: 18px !important; padding: 18px !important; margin-bottom: 16px !important; line-height: 1.7 !important; }
.card-planner { background: #062A18 !important; border: 1.5px solid #7DFFB8 !important; border-radius: 18px !important; padding: 18px !important; margin-bottom: 16px !important; line-height: 1.7 !important; }
.card-pdf { background: #0A1E4D !important; border: 1.5px solid #FFD08A !important; border-radius: 18px !important; padding: 18px !important; margin-bottom: 16px !important; line-height: 1.7 !important; }
.challenge-card { background: #081A3D !important; border: 1.5px solid #7CD8FF !important; border-radius: 18px !important; padding: 18px !important; margin-bottom: 16px !important; line-height: 1.7 !important; }
.card-study { background: #062A22 !important; border: 1.5px solid #7DFFD4 !important; border-radius: 18px !important; padding: 18px !important; margin-bottom: 16px !important; line-height: 1.7 !important; }
.card-pink { background: #2A0A1E !important; border: 1.5px solid #FFB8D8 !important; border-radius: 18px !important; padding: 18px !important; margin-bottom: 16px !important; line-height: 1.7 !important; }
.card-orange { background: #2A1500 !important; border: 1.5px solid #FFC08A !important; border-radius: 18px !important; padding: 18px !important; margin-bottom: 16px !important; line-height: 1.7 !important; }
.card-red { background: #2A0808 !important; border: 1.5px solid #FFB8B8 !important; border-radius: 18px !important; padding: 18px !important; margin-bottom: 16px !important; line-height: 1.7 !important; }
.card-video { background: #1E0A1E !important; border: 1.5px solid #FFB8D8 !important; border-radius: 18px !important; padding: 18px !important; margin-bottom: 16px !important; line-height: 1.7 !important; }
.tool-new { background: #0F2A24 !important; border: 1.5px solid #7DFFD4 !important; border-radius: 16px !important; padding: 16px !important; margin-bottom: 12px !important; line-height: 1.7 !important; }
.tool-new-pink { background: #2A0A1E !important; border: 1.5px solid #FFB8D8 !important; border-radius: 16px !important; padding: 16px !important; margin-bottom: 12px !important; line-height: 1.7 !important; }
.tool-new-orange { background: #2A1500 !important; border: 1.5px solid #FFC08A !important; border-radius: 16px !important; padding: 16px !important; margin-bottom: 12px !important; line-height: 1.7 !important; }
.tool-new-green { background: #062A18 !important; border: 1.5px solid #7DFFB8 !important; border-radius: 16px !important; padding: 16px !important; margin-bottom: 12px !important; line-height: 1.7 !important; }
.tool-new-red { background: #2A0808 !important; border: 1.5px solid #FFB8B8 !important; border-radius: 16px !important; padding: 16px !important; margin-bottom: 12px !important; line-height: 1.7 !important; }
.tip-box { background: #0A1E4D !important; border: 1.5px solid #7CD8FF !important; border-left: 6px solid #00CFFF !important; border-radius: 12px !important; padding: 14px !important; margin-bottom: 16px !important; font-size: 12px !important; line-height: 1.7 !important; }
.section-title { font-size: 18px !important; font-weight: 800 !important; color: white !important; margin: 22px 0px 10px 0px !important; }
.section-sub { font-size: 12px !important; color: #8FC8FF !important; margin-bottom: 14px !important; line-height: 1.6 !important; }
.stTextInput>div>div>input, .stTextArea>div>div>textarea { background: #081A3D !important; color: white !important; border-radius: 13px !important; border: 1.5px solid #7CD8FF !important; }
[data-testid="stSidebar"] { background: #020814 !important; border-right: 1.5px solid #7CD8FF; }
.chat-user { max-width: 85% !important; margin-left: auto !important; margin-right: 0px !important; margin-top: 10px !important; margin-bottom: 6px !important; padding: 12px 14px !important; border-radius: 18px 18px 4px 18px !important; font-size: 13px !important; line-height: 1.7 !important; background: #0A1E4D !important; border: 1.5px solid #7CD8FF !important; color: white !important; }
.chat-ai { max-width: 92% !important; margin-left: 0px !important; margin-right: auto !important; margin-top: 6px !important; margin-bottom: 14px !important; padding: 14px !important; border-radius: 18px 18px 18px 4px !important; font-size: 13.5px !important; line-height: 1.7 !important; background: #081A3D !important; border: 1.5px solid #7CD8FF !important; }
.chat-label { font-size: 9px !important; font-weight: 800 !important; color: #00CFFF !important; margin-bottom: 6px !important; letter-spacing: 1.2px !important; }
.login-box { background: #081A3D !important; border: 1.5px solid #7CD8FF !important; border-radius: 24px !important; padding: 28px 20px !important; text-align: center !important; line-height: 1.7 !important; }
.login-box h1 { font-size: 36px !important; margin: 0px !important; }
.login-box p { font-size: 14px !important; color: #B8DCFF !important; line-height: 1.7 !important; }
.stats-row { display: flex !important; gap: 8px !important; margin-bottom: 14px !important; }
.stat-card { flex: 1 !important; background: #0A1E4D !important; border: 1.5px solid #7CD8FF !important; border-radius: 14px !important; padding: 12px 2px !important; text-align: center !important; }
.stat-card b { display: block !important; font-size: 18px !important; color: white !important; }
.stat-card span { font-size: 10px !important; color: #8FC8FF !important; }
.latest-box { max-width: 96% !important; background: #0A1E4D !important; border: 1.5px solid #7CD8FF !important; border-radius: 18px 18px 18px 4px !important; padding: 16px !important; margin-bottom: 14px !important; font-size: 13.5px !important; line-height: 1.7 !important; }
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
if "chat_sessions" not in st.session_state:
    st.session_state.chat_sessions = []
if "current_session_idx" not in st.session_state:
    st.session_state.current_session_idx = None
if "analytics" not in st.session_state:
    st.session_state.analytics = {"questions": 0, "quizzes": 0, "notes": 0, "summaries": 0, "streak": 1, "xp": 0}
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
    st.session_state.chat_act = "Send"
if "brain_sel" not in st.session_state:
    st.session_state.brain_sel = "🤖 LLM"
if "nav_sel" not in st.session_state:
    st.session_state.nav_sel = "💬 Chat"

# BUG FIX - Purane bina emoji wale values ko naye emoji wale me badlo, taaki KeyError na aaye
if st.session_state.get("brain_sel") in ["LLM", "RAG"]:
    st.session_state.brain_sel = "🤖 LLM" if st.session_state.brain_sel == "LLM" else "📄 RAG"
if st.session_state.get("nav_sel") in ["Chat", "Tools", "PDF", "Videos"]:
    _nav_fix = {"Chat": "💬 Chat", "Tools": "🛠️ Tools", "PDF": "📄 PDF", "Videos": "🎥 Videos"}
    st.session_state.nav_sel = _nav_fix[st.session_state.nav_sel]
if st.session_state.get("quick_pick") in ["Learn", "Practice", "Plan"]:
    _q_fix = {"Learn": "📚 Learn", "Practice": "✍️ Practice", "Plan": "📅 Plan"}
    st.session_state.quick_pick = _q_fix[st.session_state.quick_pick]
if st.session_state.get("chat_act") in ["Send", "Listen"]:
    st.session_state.chat_act = "📤 Send" if st.session_state.chat_act == "Send" else "🔊 Listen"

def save_current_session():
    if st.session_state.chat:
        title = st.session_state.chat[0]["content"][:35] if st.session_state.chat else "New Chat"
        if st.session_state.current_session_idx is not None and st.session_state.current_session_idx < len(st.session_state.chat_sessions):
            st.session_state.chat_sessions[st.session_state.current_session_idx] = {"title": title, "messages": list(st.session_state.chat)}
        else:
            st.session_state.chat_sessions.append({"title": title, "messages": list(st.session_state.chat)})
            st.session_state.current_session_idx = len(st.session_state.chat_sessions)-1

def ask_ai(question, mode=None, detail=None, lang=None, extra="", bot_mode=None, context=""):
    if mode is None:
        mode = st.session_state.mode
    if detail is None:
        detail = st.session_state.detail
    if lang is None:
        lang = st.session_state.lang
    if bot_mode is None:
        bot_mode = st.session_state.bot_mode
    prompt = build_prompt(question, mode, detail, lang, extra, bot_mode, context)
    return call_groq_llm(prompt, GROQ_KEY, st.session_state.model_name, st.session_state.temperature)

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

def seg_box(key, options):
    current = st.session_state.get(key, options[0])
    if current not in options:
        current = options[0]
        st.session_state[key] = current
    cols = st.columns(len(options), gap="small")
    for col, opt in zip(cols, options):
        with col:
            if st.button(opt, key=f"{key}_btn_{opt}", type="primary" if opt == current else "secondary", use_container_width=True):
                st.session_state[key] = opt
                st.rerun()
    return st.session_state.get(key, options[0])

def show_chat():
    st.markdown("### Chat")
    st.caption("Your message on right, AI answer on left.")
    if not st.session_state.chat:
        st.markdown("<div class='card'><p>No chat yet. Ask a question above.</p><p>Try: Teach Me Gen AI / Teach Me Python</p></div>", unsafe_allow_html=True)
        return
    chat = st.session_state.chat
    for i in range(len(chat)-1, -1, -2):
        ai_msg = chat[i] if chat[i]["role"] == "assistant" else None
        user_msg = chat[i-1] if i-1 >= 0 and chat[i-1]["role"] == "user" else None
        if ai_msg is None and chat[i]["role"] == "user":
            st.markdown(f"<div class='chat-user'><div class='chat-label'>YOU</div>{chat[i]['content']}</div>", unsafe_allow_html=True)
            st.markdown("<div class='chat-ai'><div class='chat-label'>NEURODOCS AI</div>Thinking...</div>", unsafe_allow_html=True)
            continue
        if user_msg:
            st.markdown(f"<div class='chat-user'><div class='chat-label'>YOU</div>{user_msg['content']}</div>", unsafe_allow_html=True)
        if ai_msg:
            if i == len(chat)-1:
                st.markdown(f"<div class='latest-box'><div class='chat-label'>NEURODOCS AI - LATEST</div>{ai_msg['content']}</div>", unsafe_allow_html=True)
                act = seg_box(f"chat_act_{i}", ["Copy", "Favourite", "Listen"])
                if act == "Copy":
                    st.toast("Long press on answer to copy.")
                if act == "Favourite":
                    if st.button("Save to Favourites", key=f"fav_btn_{i}"):
                        st.session_state.favourites.append(ai_msg['content'][:100])
                        st.success("Saved!")
                if act == "Listen":
                    if st.button("Play Voice", key=f"listen_btn_{i}"):
                        audio_bytes = speak_text_fast(ai_msg['content'])
                        if audio_bytes:
                            autoplay_audio(audio_bytes)
            else:
                st.markdown(f"<div class='chat-ai'><div class='chat-label'>NEURODOCS AI</div>{ai_msg['content']}</div>", unsafe_allow_html=True)

if st.session_state.pending_q and st.session_state.user:
    q_to_ask = st.session_state.pending_q
    st.session_state.pending_q = ""
    if q_to_ask not in st.session_state.search_history:
        st.session_state.search_history.insert(0, q_to_ask)
    st.session_state.chat.append({"role": "user", "content": q_to_ask})
    with st.spinner("Thinking..."):
        ans = ask_ai(q_to_ask)
    st.session_state.chat.append({"role": "assistant", "content": ans})
    st.session_state.last_answer = ans
    st.session_state.analytics["questions"] += 1
    st.session_state.analytics["xp"] += 5
    st.session_state.current_page = "Chat"
    st.rerun()

if not st.session_state.user:
    st.markdown("<div class='login-box'><h1>🧠 NeuroDocs AI</h1><p>Learn Anything, From Anywhere<br>Your Personal AI Study Buddy<br><br>Unlimited Questions - YouTube Summary - PDF Chat - Mock Test - Flashcards - Study Plan</p></div>", unsafe_allow_html=True)
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    if st.button("One Click Login - Direct Entry", key="direct_login_btn_main", use_container_width=True, type="primary"):
        st.session_state.user = "Viraj"
        st.session_state.goal = "Top in Exam"
        st.success("Welcome Viraj!")
        time.sleep(0.5)
        st.rerun()
    st.markdown("<p style='text-align:center;opacity:0.7'>— OR —</p>", unsafe_allow_html=True)
    st.markdown("<div class='card'><h2>Welcome Back</h2><p>Login to start your study journey.<br>New here? Same form will create your account in 10 seconds.</p></div>", unsafe_allow_html=True)
    name = st.text_input("Your Name", placeholder="e.g. Viraj", key="login_name_input")
    pin = st.text_input("Create Any Password", type="password", placeholder="e.g. mysecret123", key="login_pin_input")
    goal_pick = st.selectbox("Your Goal", ["Top in Exam", "Learn Coding", "Board Exam", "Competitive Exam", "Learn English", "Become Gen AI Engineer"], key="login_goal_select")
    if st.button("Login or Signup - It is FREE", key="login_signup_btn_main", use_container_width=True):
        if name.strip() and len(pin.strip()) >= 1:
            hashed = hashlib.sha256(pin.strip().encode()).hexdigest()
            row = user_db.execute("SELECT * FROM users WHERE name=?", (name.strip(),)).fetchone()
            if row:
                if row[1] == hashed:
                    st.session_state.user = name.strip()
                    st.session_state.goal = goal_pick
                    st.rerun()
                else:
                    st.error("Wrong Password. Enter correct password or use a new name")
            else:
                user_db.execute("INSERT INTO users VALUES (?,?)", (name.strip(), hashed))
                user_db.commit()
                st.session_state.user = name.strip()
                st.session_state.goal = goal_pick
                st.success("Account Created. Welcome!")
                st.rerun()
        else:
            st.warning("Please enter your Name and Password")
    if GROQ_KEY:
        st.success("API Key Active - Ready to Use")
    else:
        st.warning("API Key not found. Add in Secrets or Sidebar Manual Key.")
    st.markdown("<div class='card-sky'><h2>What You Get</h2><p>Unlimited Questions<br>YouTube Summary<br>PDF Chat with RAG<br>Mock Test + Timer<br>7-Day Study Plan<br>Flashcards<br>Previous Chats Saved<br>Daily Goal + XP Points</p></div>", unsafe_allow_html=True)
    st.stop()

level = "Beginner"
xp = st.session_state.analytics["xp"]
if xp >= 100:
    level = "master"
elif xp >= 50:
    level = "moderate"
elif xp >= 20:
    level = "beginner"
xp_percent = min(int((xp % 100) / 100 * 100), 100)
st.markdown(f"<div class='top-bar'><div><h1>🧠 NeuroDocs AI</h1><p>Welcome back, <b>{st.session_state.user}</b> 👋<br>Level: {level} • Goal: {st.session_state.goal}</p></div></div>", unsafe_allow_html=True)
focus_list = ["Gen AI Roadmap - Day 1: Python Basics", "Python - Variables and Loops", "LLM - What is LLM?", "RAG - How PDF Chat Works", "Interview Prep - Top 5 Questions"]
focus_today = focus_list[st.session_state.analytics["questions"] % len(focus_list)]
quotes = ["Small steps every day make a big future.", "Consistency beats motivation.", "Learn today, lead tomorrow.", "Your future is built today."]
quote_today = quotes[st.session_state.analytics["questions"] % len(quotes)]
st.markdown(f"<div class='hero-card'><b>🎯 Today's Focus</b><br>{focus_today}<br><br><span style='font-size:12px;color:#D6F0FF'>Goal: {st.session_state.goal}<br>XP: {xp} | Streak: {st.session_state.analytics['streak']} day | Level: {level}</span><br><br><i>\"{quote_today}\"</i></div>", unsafe_allow_html=True)
a_real = st.session_state.analytics
st.markdown("<div class='stats-row'><div class='stat-card'><b>" + str(a_real["questions"]) + "</b><span>Questions</span></div><div class='stat-card'><b>" + str(a_real["quizzes"]) + "</b><span>Quizzes</span></div><div class='stat-card'><b>" + str(a_real["streak"]) + "d</b><span>Streak</span></div><div class='stat-card'><b>" + str(a_real["xp"]) + "</b><span>XP</span></div></div>", unsafe_allow_html=True)
st.progress(xp_percent / 100)
st.caption(f"XP Progress: {xp} / 100 - {xp_percent}% to next level")
st.session_state.quick_pick = seg_box("quick_pick", ["📚 Learn", "✍️ Practice", "📅 Plan"])
if st.session_state.quick_pick == "📚 Learn":
    st.markdown("<div class='card-sky'><b>Learn Now</b><br>Pick a trending question below in Chat and start.<br>Easy and fast.</div>", unsafe_allow_html=True)
if st.session_state.quick_pick == "✍️ Practice":
    st.markdown("<div class='card-pink'><b>Practice Now</b><br>Go to Tools - Study - Start Quiz.<br>Test yourself daily.</div>", unsafe_allow_html=True)
if st.session_state.quick_pick == "📅 Plan":
    st.markdown("<div class='card-planner'><b>Plan Now</b><br>Go to Tools - Planner - Make My Study Plan.<br>Plan your week.</div>", unsafe_allow_html=True)
challenges = ["What is Python? Explain in 3 lines.", "What is Gen AI? Give 2 examples.", "What is RAG? Explain simply.", "What is LLM? Explain simply."]
day_chal = challenges[a_real["questions"] % len(challenges)]
st.markdown(f"<div class='challenge-card'><b>🔥 Daily Challenge</b><br>{day_chal}<br><br><span style='font-size:12px;opacity:0.8'>Complete it and get +10 XP</span></div>", unsafe_allow_html=True)
if st.button("Take Daily Challenge", key="daily_chal_btn"):
    set_pending(day_chal + " This is my daily challenge, give answer and give me next challenge also.")

with st.sidebar:
    st.markdown("## Hi, " + str(st.session_state.user) + " 👋")
    st.caption("Level: " + level + " - NeuroDocs AI")
    if st.button("Logout", key="logout_btn_main"):
        save_current_session()
        st.session_state.user = None
        st.rerun()
    st.markdown("## API Status")
    if SECRET_KEY:
        st.success("Secret Key Found")
    else:
        st.warning("Secret Key Not Found")
    if GROQ_KEY:
        st.success("Active Key Ready")
    else:
        st.error("No Key Found")
    manual = st.text_input("Manual API Key - Paste Your Groq Key Here", type="password", value=st.session_state.manual_key, key="manual_key_input_sidebar", placeholder="gsk_...")
    if manual != st.session_state.manual_key:
        st.session_state.manual_key = manual
        st.success("Manual Key Saved!")
        st.rerun()
    if st.button("Use Secret Key Again", key="use_secret_key_btn"):
        st.session_state.manual_key = ""
        st.rerun()
    st.markdown("[Get Free Groq Key](https://console.groq.com)")
    st.divider()
    st.markdown("## AI Settings")
    model_pick = seg_box("sidebar_model", ["120B", "20B"])
    st.session_state.model_name = "openai/gpt-oss-120b" if model_pick == "120B" else "openai/gpt-oss-20b"
    st.caption("120B = Most Powerful | 20B = Fast")
    st.session_state.mode = st.selectbox("Style", ["Simple Explain", "Story Mode", "Exam Mode", "Funny Mode"], index=["Simple Explain", "Story Mode", "Exam Mode", "Funny Mode"].index(st.session_state.mode), key="sidebar_style_select")
    st.session_state.detail = st.slider("Detail Level", 1, 5, st.session_state.detail, key="sidebar_detail_slider")
    st.session_state.lang = st.selectbox("Language", ["Simple English", "English"], index=0 if st.session_state.lang == "Simple English" else 1, key="sidebar_lang_select")
    st.session_state.temperature = st.slider("Temperature - Creativity", 0.0, 1.0, st.session_state.temperature, step=0.1, key="sidebar_temp_slider")
    st.session_state.voice_on = st.checkbox("Auto Voice Answer On", value=st.session_state.voice_on, key="sidebar_voice_toggle")
    st.divider()
    st.markdown("## Search History")
    if not st.session_state.search_history:
        st.caption("No searches yet.")
    else:
        for h in st.session_state.search_history[:5]:
            if st.button(h[:30], key="hist_" + h[:12]):
                set_pending(h)
    if st.session_state.search_history:
        if st.button("Clear History", key="clear_hist_btn"):
            st.session_state.search_history = []
            st.rerun()
    st.divider()
    st.markdown("## My Daily Goal")
    st.write("Goal: " + str(st.session_state.goal))
    daily_done = st.slider("Today Progress Percent", 0, 100, 20, key="daily_slider_main")
    st.progress(daily_done / 100)
    st.divider()
    st.markdown("## Favourites")
    if not st.session_state.favourites:
        st.caption("No favourites yet.")
    else:
        for i, f in enumerate(st.session_state.favourites[:3]):
            st.caption(f"{i+1}. {f[:60]}...")
    st.divider()
    st.markdown("## Memory Chat")
    st.caption(f"Saved: {len(st.session_state.chat_sessions)} | Current: {len(st.session_state.chat)}")
    if st.button("New Chat", key="new_chat_btn_main", use_container_width=True):
        save_current_session()
        st.session_state.chat = []
        st.session_state.current_session_idx = None
        st.session_state.last_answer = ""
        st.session_state.current_page = "Chat"
        st.session_state.bot_mode = "LLM Bot"
        st.rerun()
    for idx, sess in enumerate(st.session_state.chat_sessions):
        if st.button(sess["title"][:28], key="open_" + str(idx), use_container_width=True):
            save_current_session()
            st.session_state.chat = list(sess["messages"])
            st.session_state.current_session_idx = idx
            st.session_state.current_page = "Chat"
            st.session_state.bot_mode = "LLM Bot"
            st.rerun()
        if st.button("Delete", key="del_" + str(idx)):
            del st.session_state.chat_sessions[idx]
            if st.session_state.current_session_idx == idx:
                st.session_state.chat = []
                st.session_state.current_session_idx = None
            st.rerun()
    if st.session_state.chat_sessions:
        if st.button("Delete All Chats", key="delete_all_chats_main", use_container_width=True):
            st.session_state.chat_sessions = []
            st.session_state.chat = []
            st.session_state.current_session_idx = None
            st.rerun()
st.markdown("### 🧠 Choose Your Brain")
brain_pick = seg_box("brain_sel", ["🤖 LLM", "📄 RAG"])
if brain_pick == "🤖 LLM" and st.session_state.bot_mode != "LLM Bot":
    switch_to_llm()
if brain_pick == "📄 RAG" and st.session_state.bot_mode != "RAG Bot (PDF)":
    switch_to_rag()
st.markdown("### 🧭 Navigate")
nav_pick = seg_box("nav_sel", ["💬 Chat", "🛠️ Tools", "📄 PDF", "🎥 Videos"])
page_map = {"💬 Chat": "Chat", "🛠️ Tools": "Tools", "📄 PDF": "PDF Chat", "🎥 Videos": "Videos"}
target_page = page_map.get(nav_pick, "Chat")
if target_page != st.session_state.current_page:
    if target_page == "PDF Chat":
        switch_to_rag()
    elif target_page == "Chat":
        switch_to_llm()
    else:
        st.session_state.current_page = target_page
        st.rerun()
st.markdown(f"<div class='tip-box'>You are on: <b>{st.session_state.current_page}</b><br>Bot: <b>{st.session_state.bot_mode}</b></div>", unsafe_allow_html=True)

if st.session_state.current_page == "Chat":
    st.markdown("<div class='section-title'>🔥 Trending Questions</div><div class='section-sub'>Select one, press Ask.<br>Easy and fast.</div>", unsafe_allow_html=True)
    trending = [
        "Explain Class 10 Science Chapter 1 in simple language",
        "How to remember Trigonometry formulas? Give me a trick",
        "Python Day 1 - How to make my first program?",
        "What is AI? Explain it to a Class 10 student",
        "How to do homework with ChatGPT in the right way?",
        "Make a 30 day plan for Class 10 Board exams",
        "What is RAG? Explain with a simple example",
        "What is Machine Learning? Give a real life example",
        "How to score 35+ in Science paper? Give tips",
                ]

    trend_pick = st.selectbox("Pick a trending question", trending, key="trending_select_main")
    if st.button("Ask This Question", key="trending_ask_btn", type="primary", use_container_width=True):
        if "Gen AI from zero" in trend_pick:
            set_pending("Teach me Gen AI from zero to advanced. Give full roadmap: Python, Machine Learning, Deep Learning, LLM, RAG, Projects, Portfolio, Job. Step by step, simple English, with examples.")
        elif "Gen AI Engineer" in trend_pick:
            set_pending("How to become a Gen AI Engineer? Give full roadmap from beginner to advanced with Python, ML, LLM, RAG, projects, portfolio and job tips. Simple and step by step.")
        elif "Python from zero" in trend_pick:
            set_pending("Teach me Python from zero. Start with basics, give examples, make it easy for beginner. Give day 1 to day 7 plan.")
        elif "30 days" in trend_pick:
            set_pending("How to learn AI in 30 days? Give day by day plan for beginner.")
        elif "ChatGPT and LLM" in trend_pick:
            set_pending("What is ChatGPT and LLM? Explain in simple English with real life example.")
        elif "JavaScript" in trend_pick:
            set_pending("Teach me JavaScript from zero with simple examples.")
        elif "job in AI" in trend_pick:
            set_pending("How to get a job in AI and Gen AI? Give skills, projects, portfolio and interview tips.")
        elif "What is RAG" in trend_pick:
            set_pending("What is RAG in AI? Explain in simple English with example of PDF chat.")
        else:
            set_pending("Teach me Machine Learning from zero in simple English with examples.")
    st.divider()
    st.markdown("### 💬 Chat and Speak")
    st.markdown("<div class='card-blue'><b>Type or Speak Your Question Below</b><br>Your question will go up, AI answer will come on top.<br>Easy to use.</div>", unsafe_allow_html=True)
    user_q = st.text_input("Ask anything... e.g. Teach me Gen AI", key="main_chat_input_main")
    audio = st.audio_input("Press mic and speak...", key="mic_main_input_fixed")
    if audio is not None:
        audio_bytes = audio.read()
        if audio_bytes and len(audio_bytes) > 100:
            with st.spinner("Listening..."):
                voice_text = transcribe_voice(audio_bytes, GROQ_KEY)
            if voice_text:
                st.success(f"You Said: {voice_text}")
                set_pending(voice_text)
            else:
                st.warning("Voice not understood. Please speak again.")
    st.session_state.chat_act = seg_box("chat_act", ["📤 Send", "🔊 Listen"])
    if st.session_state.chat_act == "📤 Send":
        if st.button("Send / Ask", key="send_chat_btn_main", use_container_width=True, type="primary"):
            if user_q.strip():
                set_pending(user_q.strip())
            else:
                st.warning("Please write something or speak first!")
    if st.session_state.chat_act == "🔊 Listen":
        if st.button("Listen Last Answer", key="speak_last_btn_main_top"):
            if st.session_state.last_answer:
                audio_bytes = speak_text_fast(st.session_state.last_answer)
                if audio_bytes:
                    autoplay_audio(audio_bytes)
                    st.success("Playing fast voice.")
            else:
                st.info("First ask a question, then press Listen.")
    st.divider()
    show_chat()

if st.session_state.current_page == "Tools":
    st.markdown("<div class='section-title'>🛠️ Tools</div><div class='section-sub'>Every tool in a separate card.<br>1, 2, 3, 4 - One below the other.</div>", unsafe_allow_html=True)
    topic = st.text_input("Write Topic - e.g. Python, Gen AI, LLM", placeholder="Type Python...", key="tool_topic_input_main", value=st.session_state.tool_topic)
    st.session_state.tool_topic = topic
    st.markdown("<div class='section-title'>1. 📚 Study Tools</div>", unsafe_allow_html=True)
    st.markdown("<div class='card-study'><b>Learn, Test and Remember</b><br>Quiz, Notes, Flashcards, Mind Map, Teach Me<br>Start learning today.</div>", unsafe_allow_html=True)
    st.markdown("<div class='tool-new'><b>📝 Make Quiz</b><br><span style='font-size:12px;color:#B8FFF0'>5 MCQs with options and answers.<br>Test yourself.</span></div>", unsafe_allow_html=True)
    if st.button("Start Quiz", key="space1_quiz"):
        set_pending(f"Make 5 MCQs on {topic.strip() if topic.strip() else 'Gen AI'}. Each with 4 options A,B,C,D and correct answer at end. Simple English.")
    st.markdown("<div class='tool-new'><b>📒 Make Notes</b><br><span style='font-size:12px;color:#B8FFF0'>Exam notes with definitions and examples.<br>Easy to revise.</span></div>", unsafe_allow_html=True)
    if st.button("Make Notes", key="space1_notes"):
        set_pending(f"Make exam notes on {topic.strip() if topic.strip() else 'Python'} with headings, definitions, examples, important points. Simple English.")
    st.markdown("<div class='tool-new'><b>🃏 Flashcards</b><br><span style='font-size:12px;color:#B8FFF0'>8 flashcards in Q and A format.<br>Easy to remember.</span></div>", unsafe_allow_html=True)
    if st.button("Make Flashcards", key="space1_flash"):
        set_pending(f"Make 8 flashcards on {topic.strip() if topic.strip() else 'Python'}. Format: Q: ... A: ... Simple English.")
    st.markdown("<div class='tool-new'><b>🌳 Mind Map</b><br><span style='font-size:12px;color:#B8FFF0'>Full topic in tree format.<br>See full picture.</span></div>", unsafe_allow_html=True)
    if st.button("Make Mind Map", key="space1_mind"):
        set_pending(f"Make mind map for {topic.strip() if topic.strip() else 'Gen AI'} in tree format with branches. Simple English.")
    st.markdown("<div class='tool-new'><b>👨‍🏫 Teach Me</b><br><span style='font-size:12px;color:#B8FFF0'>Like a friendly teacher, step by step.<br>Very simple.</span></div>", unsafe_allow_html=True)
    if st.button("Teach Me This Topic", key="space1_teach"):
        set_pending(f"Teach me {topic.strip() if topic.strip() else 'Gen AI'} from zero in simple English with examples, step by step. Like a friendly teacher.")
    st.markdown("<div class='tool-new'><b>⏱️ Mock Test</b><br><span style='font-size:12px;color:#B8FFF0'>5 MCQs with timer.<br>Real exam feeling.</span></div>", unsafe_allow_html=True)
    if st.button("Start Mock Test", key="space1_mock"):
        set_pending(f"Make a mock test of 5 MCQs on {topic.strip() if topic.strip() else 'Gen AI'} with timer 5 minutes. Give questions, options, and answers at end. Simple English.")
    st.markdown("<div class='section-title'>2. ✨ Summary Tools</div>", unsafe_allow_html=True)
    st.markdown("<div class='card-pink'><b>Short, Clear and Fast</b><br>Summary of any topic, YouTube video, or code<br>Save your time.</div>", unsafe_allow_html=True)
    st.markdown("<div class='tool-new-pink'><b>📄 Make Summary</b><br><span style='font-size:12px;color:#FFC2DD'>10 simple points with headings.<br>Quick revision.</span></div>", unsafe_allow_html=True)
    if st.button("Make Summary", key="space2_summary"):
        set_pending(f"Make summary of {topic.strip() if topic.strip() else 'Gen AI'} in 10 simple points with headings. Simple English.")
    st.markdown("<div class='tool-new-pink'><b>💻 Code Explainer</b><br><span style='font-size:12px;color:#FFC2DD'>Line by line code in simple English.<br>Easy to understand.</span></div>", unsafe_allow_html=True)
    if st.button("Explain Code", key="space2_code"):
        set_pending(f"Explain code concept {topic.strip() if topic.strip() else 'Python function'} in simple English line by line with example.")
    st.markdown("<div class='section-title'>▶️ YouTube Tools</div>", unsafe_allow_html=True)
    st.markdown("<div class='card-red'><b>YouTube Summary</b><br>Paste link, get summary + quiz + notes.<br>Watch less, learn more.</div>", unsafe_allow_html=True)
    yt_link = st.text_input("Paste YouTube Link for Summary", placeholder="https://youtube.com/watch?v=...", key="yt_link_input_main")
    st.markdown("<div class='tool-new-red'><b>▶️ YouTube Video</b><br><span style='font-size:12px;color:#FFC2C2'>Summary + Quiz + Notes in one.<br>Fast learning.</span></div>", unsafe_allow_html=True)
    if st.button("YouTube Summary + Quiz + Notes", key="space2_yt"):
        if not yt_link.strip():
            st.warning("Paste YouTube Link first!")
        else:
            set_pending(f"Summarize this YouTube video: {yt_link}. Give 10 points summary, 5 MCQs and short notes. Simple English.")
    st.markdown("<div class='section-title'>3. 💼 Career Tools</div>", unsafe_allow_html=True)
    st.markdown("<div class='card-orange'><b>Learn and Get Job</b><br>Interview, Projects, Resume, Career<br>Build your future.</div>", unsafe_allow_html=True)
    st.markdown("<div class='tool-new-orange'><b>🎤 Interview Questions</b><br><span style='font-size:12px;color:#FFD2A8'>10 Q and A for fresher job.<br>Be ready for interview.</span></div>", unsafe_allow_html=True)
    if st.button("Interview Questions", key="space3_interview"):
        set_pending(f"Make 10 interview questions and answers on {topic.strip() if topic.strip() else 'Gen AI'} for fresher job. Simple English.")
    st.markdown("<div class='tool-new-orange'><b>🚀 Project Ideas</b><br><span style='font-size:12px;color:#FFD2A8'>5 portfolio projects to get job.<br>Show your skills.</span></div>", unsafe_allow_html=True)
    if st.button("Project Ideas", key="space3_project"):
        set_pending(f"Give 5 best project ideas on {topic.strip() if topic.strip() else 'Python'} for portfolio to get job. With steps and tools. Simple English.")
    st.markdown("<div class='tool-new-orange'><b>📋 Resume Builder</b><br><span style='font-size:12px;color:#FFD2A8'>Professional resume template.<br>Get shortlisted.</span></div>", unsafe_allow_html=True)
    if st.button("Resume Builder", key="space3_resume"):
        set_pending(f"Make a professional resume template for {topic.strip() if topic.strip() else 'Gen AI Engineer'} fresher. Include Summary, Skills, Projects, Education, Contact. Simple English.")
    st.markdown("<div class='tool-new-orange'><b>✍️ Grammar Fixer</b><br><span style='font-size:12px;color:#FFD2A8'>Original, corrected and why.<br>Improve English.</span></div>", unsafe_allow_html=True)
    if st.button("Grammar Fixer", key="space3_grammar"):
        set_pending(f"Fix grammar and make this sentence better in simple English: {topic.strip() if topic.strip() else 'My English sentence'}. Show original, corrected, and why.")
    st.markdown("<div class='tool-new-orange'><b>📝 Essay Writer</b><br><span style='font-size:12px;color:#FFD2A8'>200 word simple essay.<br>For school and college.</span></div>", unsafe_allow_html=True)
    if st.button("Essay Writer", key="space3_essay"):
        set_pending(f"Write a simple 200 word essay on {topic.strip() if topic.strip() else 'My School'} in Simple English for school student.")
    st.markdown("<div class='tool-new-orange'><b>🎯 Career Counselor</b><br><span style='font-size:12px;color:#FFD2A8'>Full career plan with skills and jobs.<br>Clear roadmap.</span></div>", unsafe_allow_html=True)
    if st.button("Career Counselor", key="space3_career"):
        set_pending(f"I want to build career in {topic.strip() if topic.strip() else 'Gen AI'}. Give full career plan: what to learn, what jobs, salary, skills, roadmap. Simple English.")
    st.markdown("<div class='section-title'>4. 📅 Study Planner</div>", unsafe_allow_html=True)
    st.markdown("<div class='card-planner'><b>Plan Your Week</b><br>Select days and hours, AI will make your full plan.<br>Stay consistent.</div>", unsafe_allow_html=True)
    st.session_state.planner_days = st.selectbox("How Many Days?", [3, 7, 14, 30], index=[3, 7, 14, 30].index(st.session_state.planner_days) if st.session_state.planner_days in [3, 7, 14, 30] else 1, key="planner_days_select")
    st.session_state.planner_hours = st.selectbox("Hours Per Day?", [1, 2, 3, 4], index=[1, 2, 3, 4].index(st.session_state.planner_hours) if st.session_state.planner_hours in [1, 2, 3, 4] else 1, key="planner_hours_select")
    planner_goal = st.text_input("Planner Goal - e.g. Learn Python, Exam, Gen AI Job", placeholder="Write your goal...", key="planner_goal_input")
    st.markdown("<div class='tool-new-green'><b>📅 My Plan</b><br><span style='font-size:12px;color:#A8FFC8'>Daily tasks + Revision + Test.<br>Full plan in one click.</span></div>", unsafe_allow_html=True)
    if st.button("Make My Study Plan", key="space4_planner_btn", type="primary", use_container_width=True):
        g = planner_goal.strip() if planner_goal.strip() else (topic.strip() if topic.strip() else "Gen AI Engineer")
        set_pending(f"Make {st.session_state.planner_days}-day study plan for {g}. I can study {st.session_state.planner_hours} hours per day. Give daily tasks, revision, test, and motivation. Simple English. Goal: {st.session_state.goal}")

if st.session_state.current_page == "PDF Chat":
    st.markdown("<div class='section-title'>📄 PDF Chat - RAG Bot Active</div>", unsafe_allow_html=True)
    st.markdown("<div class='card-pdf'><h3>You Are In PDF Section</h3><p>Upload PDF, build brain, then ask questions only from your PDF.<br>All in one place.<br>Orange border = PDF Zone.</p></div>", unsafe_allow_html=True)
    st.markdown(f"**Current Document:** {st.session_state.doc_name}")
    st.markdown("<div class='card'><b>Step 1:</b> Upload PDF<br><b>Step 2:</b> Build Brain<br><b>Step 3:</b> Ask Question Below</div>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload PDF", type=["pdf"], key="pdf_uploader_main_fixed")
    if uploaded is not None:
        if st.button("Build Brain From PDF", key="build_brain_btn_main", type="primary"):
            with st.spinner("Reading PDF, building brain..."):
                try:
                    with open("temp_upload.pdf", "wb") as f:
                        f.write(uploaded.read())
                    loader = PyPDFLoader("temp_upload.pdf")
                    docs = loader.load()
                    vs = build_brain_from_docs(docs)
                    if vs is not None:
                        st.session_state.vectorstore = vs
                        st.session_state.doc_name = uploaded.name
                        st.session_state.bot_mode = "RAG Bot (PDF)"
                        st.session_state.current_page = "PDF Chat"
                        st.success(f"Brain Ready! Now ask from RAG Bot below. Document: {uploaded.name}")
                    else:
                        st.session_state.doc_name = uploaded.name
                        st.success("PDF Loaded! Ask below.")
                    st.rerun()
                except Exception as e:
                    st.error(f"PDF Error: {str(e)[:300]}")
    st.divider()
    st.markdown("### Ask From Your PDF - Same Page")
    rag_q = st.text_input("Ask question from PDF...", key="rag_q_input_main", placeholder="e.g. What is in this PDF? Summarize page 1")
    pdf_pick = seg_box("pdf_act", ["Ask", "Listen"])
    if pdf_pick == "Ask":
        if st.button("Ask From PDF", key="rag_ask_btn_main", type="primary"):
            if not rag_q.strip():
                st.warning("Please write question first!")
            elif st.session_state.vectorstore is None and st.session_state.doc_name == "No Document":
                st.warning("Please upload PDF first!")
            else:
                context = ""
                try:
                    if st.session_state.vectorstore is not None:
                        docs = st.session_state.vectorstore.similarity_search(rag_q, k=3)
                        context = "\n".join([d.page_content[:1500] for d in docs])
                except:
                    context = ""
                st.session_state.pending_q = ""
                st.session_state.chat.append({"role": "user", "content": f"[PDF] {rag_q}"})
                with st.spinner("Searching in PDF..."):
                    ans = ask_ai(rag_q, bot_mode="RAG Bot", context=context)
                st.session_state.chat.append({"role": "assistant", "content": ans})
                st.session_state.last_answer = ans
                st.session_state.analytics["questions"] += 1
                st.session_state.analytics["xp"] += 5
                st.success("Answer is on top!")
                st.rerun()
    if pdf_pick == "Listen":
        if st.button("Listen Answer", key="rag_speak_btn_main"):
            if st.session_state.last_answer:
                audio_bytes = speak_text_fast(st.session_state.last_answer)
                if audio_bytes:
                    autoplay_audio(audio_bytes)
    st.divider()
    show_chat()
    if st.button("Go Back to Chat (LLM)", key="pdf_back_chat_btn"):
        switch_to_llm()

if st.session_state.current_page == "Videos":
    st.markdown("<div class='section-title'>🎥 Learn From Videos</div><div class='section-sub'>Pink = Video Zone.<br>Summary + Quiz goes to Chat.</div>", unsafe_allow_html=True)
    videos = [
        {"title": "How to Become Gen AI Engineer - Full Roadmap", "desc": "Gen AI Roadmap from zero to job.", "url": "https://www.youtube.com/watch?v=aircAruvnKk", "tag": "Gen AI"},
        {"title": "Teach Me Python - Beginner to Advanced", "desc": "Learn Python in simple way.", "url": "https://www.youtube.com/watch?v=_uQrJ0TkZlc", "tag": "Python"},
        {"title": "What is LLM and ChatGPT?", "desc": "LLM explained in simple English.", "url": "https://www.youtube.com/watch?v=UPBMG5EYydo", "tag": "AI"},
        {"title": "How to Learn AI in 30 Days", "desc": "30 Days AI Plan.", "url": "https://www.youtube.com/watch?v=kMK4pWcI0s8", "tag": "AI"},
        {"title": "Python for Beginners - Full Course", "desc": "Python full course.", "url": "https://www.youtube.com/watch?v=AA6RfgP-AHU", "tag": "Python"},
        {"title": "Gen AI Projects for Portfolio", "desc": "Best projects to get job in AI.", "url": "https://www.youtube.com/watch?v=libKVRa01L8", "tag": "Gen AI"},
    ]
    search_v = st.text_input("Search Video...", key="video_search_input_main")
    filtered = videos
    if search_v.strip():
        filtered = [v for v in videos if search_v.lower() in v["title"].lower() or search_v.lower() in v["tag"].lower()]
    if not filtered:
        st.info("No video found. Try another name.")
    for i, video in enumerate(filtered):
        st.markdown(f"<div class='card-video'><h3>{video['title']}</h3><p>{video['desc']}<br>Tag: {video['tag']}</p></div>", unsafe_allow_html=True)
        v_pick = seg_box(f"video_act_{i}", ["Load", "Summary", "Quiz"])
        if v_pick == "Load":
            if st.button("Load This Video", key=f"load_video_{i}"):
                st.session_state.selected_video = video["url"]
                st.video(video["url"])
                st.success("Video Loaded!")
        if v_pick == "Summary":
            if st.button("Get Summary", key=f"video_summary_{i}"):
                set_pending(f"Make summary of {video['title']} in 10 points. Simple English.")
        if v_pick == "Quiz":
            if st.button("Get Quiz", key=f"video_quiz_{i}"):
                set_pending(f"Make 5 MCQs on {video['title']} with options and answers. Simple English.")
    if st.session_state.selected_video:
        st.divider()
        st.markdown("### Now Playing")
        st.video(st.session_state.selected_video)

st.divider()
st.markdown("<p style='text-align:center;opacity:0.6;font-size:12px'>Made with Love by Viraj & Swapnil - D.R High School, Nandurbar<br>NeuroDocs AI - 2026</p>", unsafe_allow_html=True)
