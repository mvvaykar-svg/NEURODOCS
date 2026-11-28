import streamlit as st
import time, random, os, requests, base64, re, sqlite3, hashlib
from io import BytesIO
from src.llm import get_llm
from src.brain import build_brain_from_docs, load_saved_brain
from src.memory import init_db, load_chat, save_chat, clear_memory
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

st.set_page_config(page_title="NeuroDocs AI", page_icon="🧠", layout="wide")

GROQ_KEY = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
GEMINI_KEY = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""
if not GROQ_KEY:
    GROQ_KEY = os.environ.get("GROQ_API_KEY", "")

def get_user_db():
    conn = sqlite3.connect("users.db", check_same_thread=False)
    conn.execute("CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, pin TEXT)")
    return conn
user_db = get_user_db()

def clean_for_voice(text):
    text = re.sub(r'[\U00010000-\U0010ffff]', '', text)
    text = re.sub(r'[😭🥀👋🙄😽🤣😂❤️🔥⭐🧠📚✨🎯💡📝🤔👍🙏😊😅😍🤩😎🥳]', '', text)
    text = re.sub(r'[*_`~>|]', ' ', text)
    text = re.sub(r'[^A-Za-z0-9\s.,?!]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text[:1200]

def build_prompt(question, mode, detail, lang, extra, bot_mode, context=""):
    detail_map = {1: "Answer in 1 line", 2: "Answer in short", 3: "Answer in detail", 4: "Answer in very detail with example", 5: "Answer like a full chapter with headings"}
    lang_map = {"English": "Answer in English", "Simple English": "Answer in very simple English"}
    detail_text = detail_map.get(detail, "Answer in detail")
    lang_text = lang_map.get(lang, "Answer in English")
    if bot_mode == "LLM Bot":
        return "You are NeuroDocs AI, a friendly tutor. Never give 1-word answer. Always explain with examples. Do not use emojis. Use only plain text and numbers. Style: " + mode + ". Detail: " + detail_text + ". Language: " + lang_text + ". " + extra + " Question: " + question
    else:
        return "You are NeuroDocs AI RAG assistant. Answer ONLY from Context. If not found, say Not found in your document. Never stop in 1 word. Explain fully. Do not use emojis. Style: " + mode + ". Detail: " + detail_text + ". Language: " + lang_text + ". " + extra + " Context: " + context + " Question: " + question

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
            return "API Key not found in Secrets. Please add GROQ_API_KEY in Streamlit Cloud Settings Secrets."
        headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
        data = {"model": model_name, "messages": [{"role": "user", "content": prompt}], "temperature": temperature, "max_tokens": 1800}
        r = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=data, timeout=90)
        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"]
        else:
            if "120b" in model_name:
                data["model"] = "openai/gpt-oss-20b"
                r2 = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=data, timeout=90)
                if r2.status_code == 200:
                    return r2.json()["choices"][0]["message"]["content"]
            return f"Model Error. Try GPT-OSS-20B. Details: {r.text[:200]}"
    except Exception as e:
        return f"Error: {str(e)[:200]}"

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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
header[data-testid="stHeader"] { background: rgba(2, 6, 20, 0.95) !important; }
.stApp { background: radial-gradient(800px 400px at 50% 0%, rgba(0, 140, 255, 0.22), transparent), radial-gradient(600px 300px at 100% 100%, rgba(0, 210, 255, 0.12), transparent), rgb(2, 6, 20) !important; color: rgb(226, 236, 255) !important; font-family: 'Inter', sans-serif; }
h1,h2,h3 { color: white !important; font-weight: 800 !important; }
p, span, label { color: rgb(210, 224, 255) !important; }
.block-container { padding-top: 72px !important; max-width: 1120px !important; padding-left: 14px !important; padding-right: 14px !important; }
.spacer { height: 14px !important; }
.brand-shade { background: linear-gradient(135deg, rgb(0, 80, 220) 0%, rgb(0, 30, 110) 45%, rgb(0, 120, 255) 100%) !important; border: 2px solid rgb(180, 230, 255) !important; border-radius: 26px !important; padding: 26px 16px 20px 16px !important; text-align: center !important; margin-top: 6px !important; margin-bottom: 12px !important; box-shadow: 0 0 40px rgba(0, 180, 255, 0.35) !important; }
.main-title { font-size: 36px !important; font-weight: 900 !important; color: white !important; margin: 0px !important; }
.sub-title { font-size: 13px !important; color: rgb(210, 235, 255) !important; font-weight: 600 !important; margin-top: 10px !important; }
.brand-mini { display: inline-block !important; background: white !important; color: rgb(0, 40, 130) !important; font-weight: 900 !important; font-size: 11px !important; letter-spacing: 3px !important; padding: 6px 16px !important; border-radius: 20px !important; margin-bottom: 12px !important; }
.glass { background: linear-gradient(180deg, rgb(12, 26, 70), rgb(6, 12, 32)) !important; border: 2px solid rgb(160, 220, 255) !important; border-radius: 22px !important; padding: 18px !important; margin-bottom: 14px !important; box-shadow: 0 0 25px rgba(0, 180, 255, 0.18) !important; }
.glass-neon { background: linear-gradient(180deg, rgb(8, 22, 70), rgb(5, 10, 28)) !important; border: 2px solid rgb(0, 210, 255) !important; border-radius: 22px !important; padding: 18px !important; margin-bottom: 14px !important; }
.glass-royal { background: linear-gradient(135deg, rgb(0, 50, 160), rgb(5, 15, 50)) !important; border: 2px solid rgb(180, 230, 255) !important; border-radius: 22px !important; padding: 18px !important; margin-bottom: 14px !important; }
.tip-box { background: rgb(8, 14, 35) !important; border: 1.5px solid rgb(160, 220, 255) !important; border-left: 5px solid rgb(0, 210, 255) !important; border-radius: 14px !important; padding: 12px 14px !important; margin-bottom: 14px !important; }
.stButton>button { background: linear-gradient(135deg, rgb(0, 100, 230), rgb(0, 180, 255)) !important; color: white !important; font-weight: 700 !important; border-radius: 14px !important; border: 2px solid rgb(180, 230, 255) !important; padding: 11px 8px !important; font-size: 13px !important; width: 100% !important; margin-bottom: 6px !important; box-shadow: 0 8px 22px rgba(0, 180, 255, 0.30) !important; }
.stButton>button:hover { transform: translateY(-1px) !important; }
.stTextInput>div>div>input, .stTextArea>div>div>textarea { background: rgb(5, 9, 25) !important; color: white !important; border-radius: 14px !important; border: 2px solid rgb(160, 220, 255) !important; }
[data-testid="stSidebar"] { background: rgb(3, 6, 20) !important; border-right: 2px solid rgb(160, 220, 255); }
.chat-user { background: linear-gradient(135deg, rgb(0, 100, 230), rgb(10, 30, 90)) !important; border: 2px solid rgb(180, 230, 255) !important; border-radius: 18px !important; padding: 13px 15px !important; margin: 8px 0px 8px 10px !important; font-size: 14px !important; color: white !important; }
.chat-ai { background: rgb(8, 14, 35) !important; border: 2px solid rgb(210, 240, 255) !important; border-left: 5px solid rgb(0, 210, 255) !important; border-radius: 18px !important; padding: 13px 15px !important; margin: 8px 10px 8px 0px !important; font-size: 14px !important; color: rgb(226,236,255) !important; }
.chat-label { font-size: 10px !important; font-weight: 900 !important; color: rgb(0, 210, 255) !important; margin-bottom: 5px !important; letter-spacing: 1.2px !important; }
.login-hero { margin-top: 10px; padding: 30px 20px 24px 20px; background: linear-gradient(180deg, rgb(0, 60, 180), rgb(4, 8, 22)); border: 2px solid rgb(180, 230, 255); border-radius: 28px; text-align: center; }
.login-hero h1 { font-size: 40px !important; color: white !important; margin: 0px !important; }
.login-hero p { font-size: 15px !important; color: rgb(205, 230, 255) !important; font-weight: 600; margin-top: 10px; }
.stats-row { display: flex !important; gap: 10px !important; margin-bottom: 12px !important; }
.stat-card { flex: 1 !important; background: linear-gradient(180deg, rgb(10, 22, 65), rgb(6, 12, 32)) !important; border: 2px solid rgb(160, 220, 255) !important; border-radius: 18px !important; padding: 12px 6px !important; text-align: center !important; }
.stat-card b { display: block !important; font-size: 20px !important; color: white !important; }
.stat-card span { font-size: 11px !important; color: rgb(190, 210, 245) !important; font-weight: 600 !important; }
.stat-cyan { border-color: rgb(0, 210, 255) !important; }
.stat-cyan b { color: rgb(0, 210, 255) !important; }
.pdf-box { background: rgb(8, 14, 35) !important; border: 2px dashed rgb(0, 210, 255) !important; border-radius: 16px !important; padding: 15px !important; margin: 10px 0px 14px 0px !important; }
.bot-selector { background: linear-gradient(135deg, rgb(10, 28, 80), rgb(6, 12, 32)) !important; border: 2px solid rgb(180, 230, 255) !important; border-radius: 20px !important; padding: 14px !important; margin-bottom: 12px !important; }
.memory-box { background: rgb(8, 14, 35) !important; border: 2px solid rgb(200, 235, 255) !important; border-radius: 16px !important; padding: 12px !important; margin-bottom: 12px !important; }
.nav-bar { background: rgb(8, 14, 35) !important; border: 2px solid rgb(180, 230, 255) !important; border-radius: 18px !important; padding: 8px !important; margin-bottom: 14px !important; }
.latest-box { background: linear-gradient(135deg, rgb(0, 80, 200), rgb(0, 40, 110)) !important; border: 2px solid white !important; border-radius: 18px !important; padding: 14px !important; margin-bottom: 12px !important; }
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
if "flash_deck" not in st.session_state:
    st.session_state.flash_deck = []
if "exam" not in st.session_state:
    st.session_state.exam = None
if "analytics" not in st.session_state:
    st.session_state.analytics = {"questions": 0, "quizzes": 0, "notes": 0, "summaries": 0, "streak": 1, "xp": 0}
if "voice_on" not in st.session_state:
    st.session_state.voice_on = True
if "pending_action" not in st.session_state:
    st.session_state.pending_action = None
if "goal" not in st.session_state:
    st.session_state.goal = "Top in Exam"
if "favourites" not in st.session_state:
    st.session_state.favourites = []
for k in ["quiz", "flash", "mind", "summary", "simple", "notes", "quick_prompt"]:
    if k not in st.session_state:
        st.session_state[k] = False if k != "quick_prompt" else ""
if "mic_text" not in st.session_state:
    st.session_state.mic_text = ""
if "yt_link" not in st.session_state:
    st.session_state.yt_link = ""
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

def auto_new_chat():
    if len(st.session_state.chat) >= 10:
        save_current_session()
        st.session_state.chat = []
        st.session_state.current_session_idx = None
        clear_memory()
        st.toast("Old chat saved in memory. New chat started.")

def ask_and_show(question):
    st.session_state.chat.append({"role": "user", "content": question})
    with st.spinner("NeuroDocs is thinking..."):
        ans = ask_ai(question)
    st.session_state.chat.append({"role": "assistant", "content": ans})
    st.session_state.last_answer = ans
    st.session_state.analytics["questions"] += 1
    st.session_state.analytics["xp"] += 5
    st.session_state.current_page = "Chat"
    st.rerun()

def show_chat_reversed():
    st.markdown("### Latest Answer - On Top")
    st.caption("Newest question is on top, old questions are below. Scroll down for old history.")
    if not st.session_state.chat:
        st.markdown("<div class='glass'><p>No chat yet. Ask a question above.</p><p>Try: How to become Gen AI Engineer? / Teach me Python</p></div>", unsafe_allow_html=True)
        return
    reversed_chat = list(reversed(st.session_state.chat))
    for idx, msg in enumerate(reversed_chat):
        is_latest = (idx == 0 or idx == 1)
        label = "LATEST" if idx == 0 else ("YOU" if msg["role"] == "user" else "NEURODOCS AI")
        if msg["role"] == "user":
            st.markdown(f"<div class='chat-user'><div class='chat-label'>{label}</div>{msg['content']}</div>", unsafe_allow_html=True)
        else:
            box_class = "latest-box" if idx == 0 else "chat-ai"
            st.markdown(f"<div class='{box_class}'><div class='chat-label'>{label} - {st.session_state.model_name}</div>{msg['content']}</div>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;opacity:0.6;font-size:12px'>Old chats are below - Scroll down</p>", unsafe_allow_html=True)

if not st.session_state.user:
    st.markdown("<div class='login-hero'><div class='brand-mini'>NEURODOCS</div><h1>NeuroDocs AI</h1><p>Learn Anything, From Anywhere<br>Your Personal AI Study Buddy<br><br>Unlimited Questions - YouTube Summary - PDF Chat - Mock Test - Flashcards - Study Plan<br>100 Percent Free, No Fees</p></div>", unsafe_allow_html=True)
    st.markdown("<div class='spacer'></div>", unsafe_allow_html=True)
    if st.button("One Click Login - Direct Entry (No Password Needed)", key="direct_login_btn_main", use_container_width=True):
        st.session_state.user = "Viraj"
        st.session_state.goal = "Top in Exam"
        st.success("Welcome Viraj! API Key Active from Secrets")
        time.sleep(0.5)
        st.rerun()
    st.markdown("<p style='text-align:center;opacity:0.7'>— OR —</p>", unsafe_allow_html=True)
    lc1, lc2 = st.columns([1.2, 1])
    with lc1:
        st.markdown("<div class='glass-neon'><h2>Welcome Back</h2><p>Login to start your study journey with NeuroDocs AI. New here? Same form will create your account in 10 seconds.</p></div>", unsafe_allow_html=True)
        name = st.text_input("Your Name", placeholder="e.g. Viraj", key="login_name_input")
        pin = st.text_input("Create Any Password - Any Length", type="password", placeholder="e.g. mysecret123", key="login_pin_input")
        goal_pick = st.selectbox("Your Goal", ["Top in Exam", "Learn Coding", "Board Exam", "Competitive Exam", "Learn English", "Become Gen AI Engineer"], key="login_goal_select")
        if st.button("Login or Signup - It is FREE", key="login_signup_btn_main", use_container_width=True):
            if name.strip() and len(pin.strip())>=1:
                hashed = hashlib.sha256(pin.strip().encode()).hexdigest()
                row = user_db.execute("SELECT * FROM users WHERE name=?", (name.strip(),)).fetchone()
                if row:
                    if row[1]==hashed:
                        st.session_state.user = name.strip()
                        st.session_state.goal = goal_pick
                        st.rerun()
                    else:
                        st.error("Wrong Password. Enter the correct password or use a new name")
                else:
                    user_db.execute("INSERT INTO users VALUES (?,?)", (name.strip(), hashed))
                    user_db.commit()
                    st.session_state.user = name.strip()
                    st.session_state.goal = goal_pick
                    st.success("Account Created. Welcome to NeuroDocs AI")
                    st.rerun()
            else:
                st.warning("Please enter your Name and Password")
        st.caption("Your password is safe. No one else can see your chats.")
        if GROQ_KEY:
            st.success("API Key Active from Secrets - Ready to Use")
        else:
            st.warning("API Key not found in Secrets. Add GROQ_API_KEY in Secrets.")
    with lc2:
        st.markdown("<div class='glass-royal'><h2>What You Get</h2><p>Unlimited Questions<br>YouTube Summary<br>PDF Chat with RAG<br>Mock Test + Timer<br>7-Day Study Plan<br>Flashcards<br>Previous Chats Saved<br>Daily Goal + XP Points</p><p><b>How To Use: 1. Login - 2. Ask a Question in Chat - 3. Make Quiz or Notes - 4. Top Your Exam</b></p></div>", unsafe_allow_html=True)
    st.stop()

level = "Beginner"
if st.session_state.analytics["xp"] >= 100:
    level = "Advanced"
elif st.session_state.analytics["xp"] >= 50:
    level = "Intermediate"
elif st.session_state.analytics["xp"] >= 20:
    level = "Learning"
header_html = "<div class='brand-shade'><div class='brand-mini'>NEURODOCS</div><div class='main-title'>NeuroDocs AI</div><div class='sub-title'>Welcome back, <b>" + str(st.session_state.user) + "</b> - Level: " + level + " - Goal: " + str(st.session_state.goal) + "<br>Ask Anything - Learn From Your Videos</div></div>"
st.markdown(header_html, unsafe_allow_html=True)
a_real = st.session_state.analytics
stats_html = "<div class='stats-row'><div class='stat-card'><b>" + str(a_real["questions"]) + "</b><span>Questions</span></div><div class='stat-card'><b>" + str(a_real["quizzes"]) + "</b><span>Quizzes</span></div><div class='stat-card'><b>" + str(a_real["streak"]) + "d</b><span>Streak</span></div><div class='stat-card stat-cyan'><b>" + str(a_real["xp"]) + "</b><span>XP Points</span></div></div>"
st.markdown(stats_html, unsafe_allow_html=True)
tips = ["Small daily wins make big exam results. Study 25 min, take 5 min break.", "Do not read 3 hours straight. Revise after 1 day, your brain remembers more.", "Topper secret: Learn, Test, Revise. Same topic, 3 times, 3 days.", "One topic at a time. Finish one, then start next. Do not mix."]
tip = tips[a_real["questions"] % len(tips)]
st.markdown("<div class='tip-box'><b>Tip of the Day:</b> " + tip + "</div>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Hi, " + str(st.session_state.user))
    st.caption("Level: " + level + " - NeuroDocs AI")
    if st.button("Logout", key="logout_btn_main"):
        save_current_session()
        st.session_state.user = None
        st.rerun()
    st.markdown("## API Status")
    if GROQ_KEY:
        st.success("Groq Key Active (Secrets)")
        st.caption(f"Model: {st.session_state.model_name}")
    else:
        st.error("Groq Key Missing")
        st.caption("Add GROQ_API_KEY in Secrets")
    st.divider()
    st.markdown("## AI Settings - All Here")
    st.caption("Change here, it will apply to Chat, Tools, PDF everywhere.")
    bot_pick = st.radio("Bot Mode", ["LLM Bot", "RAG Bot (PDF)"], index=0 if st.session_state.bot_mode == "LLM Bot" else 1, key="sidebar_bot_radio")
    if bot_pick != st.session_state.bot_mode:
        st.session_state.bot_mode = bot_pick
        if bot_pick == "RAG Bot (PDF)":
            st.session_state.current_page = "PDF Chat"
        else:
            st.session_state.current_page = "Chat"
        st.rerun()
    model_pick = st.radio("AI Model", ["GPT-OSS-120B - Most Powerful", "GPT-OSS-20B - Fast"], index=0 if "120b" in st.session_state.model_name else 1, key="sidebar_model_radio")
    if "120B" in model_pick:
        st.session_state.model_name = "openai/gpt-oss-120b"
    else:
        st.session_state.model_name = "openai/gpt-oss-20b"
    st.session_state.mode = st.selectbox("Style", ["Simple Explain", "Story Mode", "Exam Mode", "Funny Mode"], index=["Simple Explain", "Story Mode", "Exam Mode", "Funny Mode"].index(st.session_state.mode), key="sidebar_style_select")
    st.session_state.detail = st.slider("Detail Level", 1, 5, st.session_state.detail, key="sidebar_detail_slider")
    st.session_state.lang = st.selectbox("Language", ["Simple English", "English"], index=0 if st.session_state.lang == "Simple English" else 1, key="sidebar_lang_select")
    st.session_state.temperature = st.slider("Temperature - Creativity", 0.0, 1.0, st.session_state.temperature, step=0.1, key="sidebar_temp_slider")
    st.caption("Low Temperature = Focused Answer, High Temperature = Creative Answer")
    st.session_state.voice_on = st.checkbox("Auto Voice Answer On - Fast Voice", value=st.session_state.voice_on, key="sidebar_voice_toggle")
    st.divider()
    st.markdown("## My Daily Goal")
    st.write("Goal: " + str(st.session_state.goal))
    daily_done = st.slider("Today Progress Percent", 0, 100, 20, key="daily_slider_main")
    st.progress(daily_done / 100)
    st.caption(str(daily_done) + " percent done today. Keep going.")
    st.divider()
    st.markdown("## Memory Chat")
    st.caption(f"Total Saved Chats: {len(st.session_state.chat_sessions)} | Current Chat: {len(st.session_state.chat)} messages")
    if st.session_state.chat_sessions:
        st.markdown(f"Last Chat Topic: {st.session_state.chat_sessions[-1]['title'][:30]}")
    if st.button("New Chat", key="new_chat_btn_main", use_container_width=True):
        save_current_session()
        st.session_state.chat = []
        st.session_state.current_session_idx = None
        st.session_state.last_answer = ""
        st.session_state.current_page = "Chat"
        st.rerun()
    st.markdown("### Previous History")
    if not st.session_state.chat_sessions and not st.session_state.chat:
        st.caption("No previous chats yet. Start a new chat in NeuroDocs AI.")
    for idx, sess in enumerate(st.session_state.chat_sessions):
        col_a, col_b = st.columns([4, 1])
        with col_a:
            if st.button(sess["title"][:28], key="open_" + str(idx), use_container_width=True):
                save_current_session()
                st.session_state.chat = list(sess["messages"])
                st.session_state.current_session_idx = idx
                st.session_state.current_page = "Chat"
                if st.session_state.chat:
                    st.session_state.last_answer = st.session_state.chat[-1]["content"] if st.session_state.chat[-1]["role"] == "assistant" else ""
                st.rerun()
        with col_b:
            if st.button("Delete", key="del_" + str(idx), help="Delete this chat"):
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

st.markdown("<div class='nav-bar'>", unsafe_allow_html=True)
nav1, nav2, nav3, nav4 = st.columns(4)
with nav1:
    if st.button("Chat", key="nav_chat_single"):
        st.session_state.current_page = "Chat"
        st.session_state.bot_mode = "LLM Bot"
        st.rerun()
with nav2:
    if st.button("Tools", key="nav_tools_single"):
        st.session_state.current_page = "Tools"
        st.rerun()
with nav3:
    if st.button("PDF Chat", key="nav_pdf_single"):
        st.session_state.current_page = "PDF Chat"
        st.session_state.bot_mode = "RAG Bot (PDF)"
        st.rerun()
with nav4:
    if st.button("Videos", key="nav_videos_single"):
        st.session_state.current_page = "Videos"
        st.rerun()
st.markdown("</div>", unsafe_allow_html=True)
st.markdown(f"<div class='tip-box'>You are on: <b>{st.session_state.current_page}</b> | Bot: <b>{st.session_state.bot_mode}</b> | Model: <b>{st.session_state.model_name}</b> | Style: <b>{st.session_state.mode}</b> | Detail: <b>{st.session_state.detail}</b> | Temp: <b>{st.session_state.temperature}</b> - Change all in Sidebar</div>", unsafe_allow_html=True)

if st.session_state.current_page == "Chat":
    st.markdown("**Quick Ask - Tap and Get Answer Instantly on Top:**")
    q1, q2 = st.columns(2)
    with q1:
        if st.button("How to Become Gen AI Engineer?", key="quick_genai_btn"):
            ask_and_show("How to become a Gen AI Engineer? Give full roadmap from beginner to advanced with Python, ML, LLM, RAG, projects, portfolio and job tips. Make it simple and step by step.")
    with q2:
        if st.button("Teach Me Python", key="quick_python_btn"):
            ask_and_show("Teach me Python from zero. Start with basics, give examples, make it easy for beginner. Give day 1 to day 7 plan.")
    q3, q4 = st.columns(2)
    with q3:
        if st.button("How to Learn AI in 30 Days?", key="quick_ai30_btn"):
            ask_and_show("How to learn AI in 30 days? Give day by day plan for beginner.")
    with q4:
        if st.button("What is ChatGPT and LLM?", key="quick_llm_btn"):
            ask_and_show("What is ChatGPT and LLM? Explain in simple English with real life example.")
    q5, q6 = st.columns(2)
    with q5:
        if st.button("Teach Me JavaScript", key="quick_js_btn"):
            ask_and_show("Teach me JavaScript from zero with simple examples.")
    with q6:
        if st.button("How to Get Job in AI?", key="quick_job_btn"):
            ask_and_show("How to get a job in AI and Gen AI? Give skills, projects, portfolio and interview tips.")
    q7, q8 = st.columns(2)
    with q7:
        if st.button("What is RAG?", key="quick_rag_btn"):
            ask_and_show("What is RAG in AI? Explain in simple English with example of PDF chat.")
    with q8:
        if st.button("Teach Me Machine Learning", key="quick_ml_btn"):
            ask_and_show("Teach me Machine Learning from zero in simple English with examples.")

    st.divider()
    st.markdown("### Chat and Speak - On Top")
    st.markdown("<div class='glass'><b>Type or Speak Your Question Below</b><br>Your question will go up, AI answer will come on top.</div>", unsafe_allow_html=True)
    user_q = st.text_input("Ask anything... e.g. How to become Gen AI Engineer?", value=st.session_state.quick_prompt, key="main_chat_input_main")
    if st.session_state.quick_prompt:
        st.session_state.quick_prompt = ""
    audio = st.audio_input("Press mic and speak...", key="mic_main_input_fixed")
    if audio is not None:
        audio_bytes = audio.read()
        if audio_bytes and len(audio_bytes) > 100:
            with st.spinner("Listening..."):
                voice_text = transcribe_voice(audio_bytes, GROQ_KEY)
            if voice_text:
                st.success(f"You Said: {voice_text}")
                st.session_state.chat.append({"role": "user", "content": voice_text})
                with st.spinner("Thinking..."):
                    ans = ask_ai(voice_text)
                st.session_state.chat.append({"role": "assistant", "content": ans})
                st.session_state.last_answer = ans
                st.session_state.analytics["questions"] += 1
                st.session_state.analytics["xp"] += 5
                st.rerun()
            else:
                st.warning("Voice not understood. Please speak again or check API Key.")
    top1, top2 = st.columns([2, 1])
    with top1:
        send_clicked = st.button("Send / Ask", key="send_chat_btn_main", use_container_width=True)
    with top2:
        speak_clicked = st.button("Listen Last Answer - Fast Voice", key="speak_last_btn_main_top")
    if send_clicked:
        if user_q.strip():
            st.session_state.chat.append({"role": "user", "content": user_q})
            with st.spinner("NeuroDocs is thinking..."):
                context = ""
                if st.session_state.bot_mode == "RAG Bot (PDF)" and st.session_state.vectorstore is not None:
                    try:
                        docs = st.session_state.vectorstore.similarity_search(user_q, k=3)
                        context = "\n".join([d.page_content[:1500] for d in docs])
                    except:
                        context = ""
                ans = ask_ai(user_q, context=context)
            st.session_state.chat.append({"role": "assistant", "content": ans})
            st.session_state.last_answer = ans
            st.session_state.analytics["questions"] += 1
            st.session_state.analytics["xp"] += 5
            auto_new_chat()
            st.rerun()
        else:
            st.warning("Please write something or speak first!")
    if speak_clicked:
        if st.session_state.last_answer:
            audio_bytes = speak_text_fast(st.session_state.last_answer)
            if audio_bytes:
                autoplay_audio(audio_bytes)
                st.success("Playing fast voice - only text and numbers, no emoji.")
            else:
                st.warning("Voice could not be created.")
        else:
            st.info("First ask a question, then press Listen.")
    st.divider()
    show_chat_reversed()

if st.session_state.current_page == "Tools":
    st.markdown("### All Tools - All 9 Tools Back")
    st.markdown("<div class='glass'><b>How it works:</b> Write any topic like Python, Gen AI, LLM, JavaScript below. Then press any tool button. Answer will go directly to Chat page on top.</div>", unsafe_allow_html=True)
    topic = st.text_input("Write Topic - e.g. Python, Gen AI, LLM, JavaScript", placeholder="Type Python and press any button...", key="tool_topic_input_main", value=st.session_state.tool_topic)
    st.session_state.tool_topic = topic
    if topic.strip():
        st.success(f"Topic Selected: {topic} - Now press any button below, answer will come in Chat on top.")
    else:
        st.info("First write a topic. Example: Python")

    st.markdown("**Main 5 Tools - You Asked For These:**")
    t1, t2, t3 = st.columns(3)
    with t1:
        if st.button("Make Quiz (5 MCQs)", key="tool_quiz_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Gen AI"
            with st.spinner("Making Quiz..."):
                ans = ask_ai(f"Make 5 MCQs on {use_topic}. Each with 4 options A,B,C,D and correct answer at end. Simple English.")
            st.session_state.chat.append({"role": "user", "content": f"Make Quiz on {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Quiz on {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            st.session_state.analytics["quizzes"] += 1
            st.session_state.analytics["xp"] += 10
            st.session_state.current_page = "Chat"
            st.success("Quiz created! Going to Chat on top...")
            time.sleep(0.5)
            st.rerun()
    with t2:
        if st.button("Make Summary", key="tool_summary_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Gen AI"
            with st.spinner("Making Summary..."):
                ans = ask_ai(f"Make summary of {use_topic} in 10 simple points with headings. Simple English.")
            st.session_state.chat.append({"role": "user", "content": f"Make Summary of {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Summary - {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            st.session_state.analytics["summaries"] += 1
            st.session_state.analytics["xp"] += 8
            st.session_state.current_page = "Chat"
            st.success("Summary created! Going to Chat on top...")
            time.sleep(0.5)
            st.rerun()
    with t3:
        if st.button("Make Notes", key="tool_notes_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Python"
            with st.spinner("Making Notes..."):
                ans = ask_ai(f"Make exam notes on {use_topic} with headings, definitions, examples, important points. Simple English.")
            st.session_state.chat.append({"role": "user", "content": f"Make Notes on {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Notes - {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            st.session_state.analytics["notes"] += 1
            st.session_state.analytics["xp"] += 8
            st.session_state.current_page = "Chat"
            st.success("Notes created! Going to Chat on top...")
            time.sleep(0.5)
            st.rerun()
    t4, t5, t6 = st.columns(3)
    with t4:
        if st.button("7-Day Study Plan", key="tool_plan_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Gen AI Engineer"
            with st.spinner("Making Plan..."):
                ans = ask_ai(f"Make 7-day study plan for {use_topic} with daily tasks, revision, test. Simple English. Goal: {st.session_state.goal}")
            st.session_state.chat.append({"role": "user", "content": f"Make 7-Day Plan for {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**7-Day Study Plan - {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            st.session_state.analytics["xp"] += 10
            st.session_state.current_page = "Chat"
            st.success("Study Plan created! Going to Chat on top...")
            time.sleep(0.5)
            st.rerun()
    with t5:
        if st.button("Flashcards", key="tool_flash_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Python"
            with st.spinner("Making Flashcards..."):
                ans = ask_ai(f"Make 8 flashcards on {use_topic}. Format: Q: ... A: ... Simple English.")
            st.session_state.chat.append({"role": "user", "content": f"Make Flashcards on {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Flashcards - {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            st.session_state.analytics["xp"] += 8
            st.session_state.current_page = "Chat"
            st.success("Flashcards created! Going to Chat on top...")
            time.sleep(0.5)
            st.rerun()
    with t6:
        if st.button("Mind Map", key="tool_mind_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Gen AI"
            with st.spinner("Making Mind Map..."):
                ans = ask_ai(f"Make mind map for {use_topic} in tree format with branches. Simple English.")
            st.session_state.chat.append({"role": "user", "content": f"Make Mind Map of {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Mind Map - {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            st.session_state.analytics["xp"] += 8
            st.session_state.current_page = "Chat"
            st.success("Mind Map created! Going to Chat on top...")
            time.sleep(0.5)
            st.rerun()
    st.markdown("**Extra Tools - For Job and Learning:**")
    t7, t8, t9 = st.columns(3)
    with t7:
        if st.button("Teach Me This Topic", key="tool_teach_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Python"
            with st.spinner(f"Teaching {use_topic}..."):
                ans = ask_ai(f"Teach me {use_topic} from zero in simple English with examples, step by step. Like a friendly teacher.")
            st.session_state.chat.append({"role": "user", "content": f"Teach me {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Learn {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            st.session_state.analytics["xp"] += 10
            st.session_state.current_page = "Chat"
            st.success(f"Teaching {use_topic}! Going to Chat...")
            time.sleep(0.5)
            st.rerun()
    with t8:
        if st.button("Interview Questions", key="tool_interview_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Gen AI"
            with st.spinner("Making Interview Questions..."):
                ans = ask_ai(f"Make 10 interview questions and answers on {use_topic} for fresher job. Simple English.")
            st.session_state.chat.append({"role": "user", "content": f"Interview Questions on {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Interview Q&A - {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            st.session_state.analytics["xp"] += 10
            st.session_state.current_page = "Chat"
            st.success("Interview Questions created! Going to Chat...")
            time.sleep(0.5)
            st.rerun()
    with t9:
        if st.button("Project Ideas", key="tool_project_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Python"
            with st.spinner("Making Project Ideas..."):
                ans = ask_ai(f"Give 5 best project ideas on {use_topic} for portfolio to get job. With steps and tools. Simple English.")
            st.session_state.chat.append({"role": "user", "content": f"Project Ideas on {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Project Ideas - {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            st.session_state.analytics["xp"] += 10
            st.session_state.current_page = "Chat"
            st.success("Project Ideas created! Going to Chat...")
            time.sleep(0.5)
            st.rerun()
    st.divider()
    st.markdown("### YouTube Summary - From Link")
    yt_link = st.text_input("Paste YouTube Link", placeholder="https://youtube.com/watch?v=...", key="yt_link_input_main")
    if st.button("Get YouTube Summary + Quiz + Notes", key="yt_summary_btn_main", use_container_width=True):
        if not yt_link.strip():
            st.warning("Please paste YouTube Link first!")
        else:
            with st.spinner("Making summary from video..."):
                video_id = ""
                try:
                    if "v=" in yt_link:
                        video_id = yt_link.split("v=")[-1].split("&")[0].split("?")[0]
                    elif "youtu.be/" in yt_link:
                        video_id = yt_link.split("youtu.be/")[-1].split("?")[0]
                    else:
                        video_id = yt_link.strip()
                except:
                    video_id = ""
                transcript_text = ""
                try:
                    from youtube_transcript_api import YouTubeTranscriptApi
                    if video_id:
                        transcript = YouTubeTranscriptApi.get_transcript(video_id)
                        transcript_text = " ".join([x['text'] for x in transcript[:150]])
                except:
                    transcript_text = ""
                if transcript_text:
                    prompt = f"Summarize this video transcript in 10 simple points, then make 5 MCQs and short notes. Simple English. Transcript: {transcript_text[:3500]}"
                else:
                    prompt = f"YouTube video link is {yt_link}. Transcript not available. Make a general summary, 5 MCQs and notes about this topic based on video link. Simple English."
                ans = ask_ai(prompt)
                st.session_state.chat.append({"role": "user", "content": f"Summarize this YouTube video: {yt_link}"})
                st.session_state.chat.append({"role": "assistant", "content": f"**YouTube Summary**\nLink: {yt_link}\n\n{ans}"})
                st.session_state.last_answer = ans
                st.session_state.analytics["summaries"] += 1
                st.session_state.analytics["xp"] += 10
                st.session_state.current_page = "Chat"
                st.success("YouTube Summary created! Going to Chat...")
                time.sleep(0.5)
                st.rerun()

if st.session_state.current_page == "PDF Chat":
    st.markdown("### PDF Chat - RAG Bot - You Are Here Because You Tapped RAG")
    st.markdown("<div class='glass-royal'><h3>RAG Mode Active</h3><p>You tapped RAG, so you are now in PDF Section. Upload PDF, build brain, then ask questions only from your PDF. All in one place.</p></div>", unsafe_allow_html=True)
    st.markdown(f"**Current Document:** {st.session_state.doc_name}")
    st.markdown("<div class='pdf-box'>Step 1: Upload PDF - Step 2: Build Brain - Step 3: Ask Question Below</div>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload PDF", type=["pdf"], key="pdf_uploader_main_fixed")
    if uploaded is not None:
        if st.button("Build Brain From PDF", key="build_brain_btn_main"):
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
                        st.success(f"Brain Ready! Now ask from RAG Bot below. Document: {uploaded.name}")
                    else:
                        text_all = "\n".join([d.page_content for d in docs[:10]])
                        st.session_state.doc_name = uploaded.name
                        st.session_state.chat.append({"role": "assistant", "content": f"PDF Loaded: {uploaded.name}\n\nFirst 2000 chars:\n{text_all[:2000]}"})
                        st.success("PDF Loaded! Ask below.")
                    st.rerun()
                except Exception as e:
                    st.error(f"PDF Error: {str(e)[:300]}")
                    st.info("Tip: PDF should be less than 10MB and text PDF, not photo PDF.")
    st.divider()
    st.markdown("### Ask From Your PDF - Same Page")
    st.caption("You do not need to go to Chat. Ask here, answer will come here on top.")
    rag_q = st.text_input("Ask question from PDF...", key="rag_q_input_main", placeholder="e.g. What is in this PDF? Summarize page 1")
    rag1, rag2 = st.columns([2, 1])
    with rag1:
        rag_ask = st.button("Ask From PDF", key="rag_ask_btn_main")
    with rag2:
        rag_speak = st.button("Listen Answer", key="rag_speak_btn_main")
    if rag_ask:
        if not rag_q.strip():
            st.warning("Please write question first!")
        elif st.session_state.vectorstore is None and st.session_state.doc_name == "No Document":
            st.warning("Please upload PDF first!")
        else:
            with st.spinner("Searching in PDF..."):
                context = ""
                try:
                    if st.session_state.vectorstore is not None:
                        docs = st.session_state.vectorstore.similarity_search(rag_q, k=3)
                        context = "\n".join([d.page_content[:1500] for d in docs])
                except:
                    context = ""
                ans = ask_ai(rag_q, bot_mode="RAG Bot", context=context)
            st.session_state.chat.append({"role": "user", "content": f"[PDF] {rag_q}"})
            st.session_state.chat.append({"role": "assistant", "content": ans})
            st.session_state.last_answer = ans
            st.session_state.analytics["questions"] += 1
            st.session_state.analytics["xp"] += 5
            st.success("Answer is on top! Scroll up.")
            st.rerun()
    if rag_speak:
        if st.session_state.last_answer:
            audio_bytes = speak_text_fast(st.session_state.last_answer)
            if audio_bytes:
                autoplay_audio(audio_bytes)
                st.success("Playing...")
    st.divider()
    st.markdown("### PDF Answers - Latest on Top")
    show_chat_reversed()
    if st.button("Go Back to Chat (LLM)", key="pdf_back_chat_btn"):
        st.session_state.current_page = "Chat"
        st.session_state.bot_mode = "LLM Bot"
        st.rerun()

if st.session_state.current_page == "Videos":
    st.markdown("### Learn From Videos")
    st.caption("Click on video - Summary + Quiz will come directly in Chat on top")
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
        st.markdown(f"<div class='glass'><h3>{video['title']}</h3><p>{video['desc']} | Tag: {video['tag']}</p></div>", unsafe_allow_html=True)
        vc1, vc2, vc3 = st.columns(3)
        vid_id = video["url"][-11:] if len(video["url"]) >= 11 else str(i)
        with vc1:
            if st.button("Load This Video", key=f"load_video_{i}_{vid_id}"):
                st.session_state.selected_video = video["url"]
                st.video(video["url"])
                st.success("Video Loaded!")
        with vc2:
            if st.button("Summary", key=f"video_summary_{i}_{vid_id}"):
                with st.spinner("Making Summary..."):
                    ans = ask_ai(f"Make summary of {video['title']} in 10 points. Simple English.")
                st.session_state.chat.append({"role": "user", "content": f"Summary of {video['title']}"})
                st.session_state.chat.append({"role": "assistant", "content": f"**{video['title']}**\n\n{ans}"})
                st.session_state.last_answer = ans
                st.session_state.current_page = "Chat"
                st.success("Summary is in Chat on top! Going to Chat...")
                time.sleep(0.5)
                st.rerun()
        with vc3:
            if st.button("Quiz", key=f"video_quiz_{i}_{vid_id}"):
                with st.spinner("Making Quiz..."):
                    ans = ask_ai(f"Make 5 MCQs on {video['title']} with options and answers. Simple English.")
                st.session_state.chat.append({"role": "user", "content": f"Quiz on {video['title']}"})
                st.session_state.chat.append({"role": "assistant", "content": f"**Quiz - {video['title']}**\n\n{ans}"})
                st.session_state.last_answer = ans
                st.session_state.analytics["quizzes"] += 1
                st.session_state.analytics["xp"] += 10
                st.session_state.current_page = "Chat"
                st.success("Quiz is in Chat on top! Going to Chat...")
                time.sleep(0.5)
                st.rerun()
    if st.session_state.selected_video:
        st.divider()
        st.markdown("### Now Playing")
        st.video(st.session_state.selected_video)
st.divider()
st.markdown("<p style='text-align:center;opacity:0.7'>Made with Love by Viraj & Swapnil - D.R High School, Nandurbar | NeuroDocs AI - 2026</p>", unsafe_allow_html=True)
