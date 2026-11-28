import streamlit as st
import time, os, requests, base64, re, sqlite3, hashlib
from io import BytesIO
from src.llm import get_llm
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
        return "You are NeuroDocs AI, a professional tutor. Never give 1-word answer. Always explain clearly with examples. Do not use emojis. Use only plain text and numbers. Be human and friendly. Style: " + mode + ". Detail: " + detail_text + ". Language: " + lang_text + ". " + extra + " Question: " + question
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
            return "API Key not found. Please add GROQ_API_KEY in Secrets or type your key manually in Sidebar under Manual API Key."
        headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
        data = {"model": model_name, "messages": [{"role": "user", "content": prompt}], "temperature": temperature, "max_tokens": 2000}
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

# PROFESSIONAL ROYAL THEME - Dark Navy + Gold + Cyan - Clean like ChatGPT
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
header[data-testid="stHeader"] { background: rgb(5, 8, 22) !important; border-bottom: 1px solid rgb(30, 45, 90) !important; }
.stApp { background: rgb(5, 8, 22) !important; color: rgb(230, 238, 255) !important; font-family: 'Inter', sans-serif; }
h1,h2,h3 { color: white !important; font-weight: 800 !important; letter-spacing: -0.3px !important; }
p, span, label { color: rgb(205, 220, 250) !important; }
.block-container { padding-top: 60px !important; max-width: 1080px !important; padding-left: 16px !important; padding-right: 16px !important; }
.top-bar { background: linear-gradient(90deg, rgb(8, 15, 40) 0%, rgb(10, 25, 70) 50%, rgb(8, 15, 40) 100%) !important; border: 1px solid rgb(45, 70, 130) !important; border-radius: 16px !important; padding: 18px 20px !important; margin-bottom: 14px !important; display: flex !important; align-items: center !important; justify-content: space-between !important; }
.top-bar h1 { font-size: 28px !important; margin: 0px !important; }
.top-bar p { font-size: 13px !important; margin: 4px 0px 0px 0px !important; color: rgb(170, 195, 240) !important; }
.pro-badge { background: linear-gradient(135deg, rgb(255, 200, 50), rgb(255, 160, 0)) !important; color: rgb(30, 20, 0) !important; font-size: 10px !important; font-weight: 900 !important; letter-spacing: 1.5px !important; padding: 5px 10px !important; border-radius: 20px !important; }
.card { background: rgb(10, 16, 38) !important; border: 1px solid rgb(35, 55, 110) !important; border-radius: 16px !important; padding: 16px !important; margin-bottom: 12px !important; }
.card:hover { border-color: rgb(0, 180, 255) !important; }
.card-royal { background: linear-gradient(135deg, rgb(12, 30, 85), rgb(8, 15, 40)) !important; border: 1px solid rgb(0, 150, 255) !important; border-radius: 16px !important; padding: 16px !important; margin-bottom: 12px !important; }
.gold-card { background: linear-gradient(135deg, rgb(25, 20, 8), rgb(10, 14, 32)) !important; border: 1px solid rgb(255, 200, 50) !important; border-radius: 16px !important; padding: 14px !important; margin-bottom: 12px !important; }
.tip-box { background: rgb(9, 14, 32) !important; border-left: 4px solid rgb(0, 180, 255) !important; border-radius: 10px !important; padding: 12px 14px !important; margin-bottom: 12px !important; }
.stButton>button { background: rgb(15, 30, 70) !important; color: white !important; font-weight: 600 !important; border-radius: 12px !important; border: 1px solid rgb(50, 75, 140) !important; padding: 10px 10px !important; font-size: 13px !important; width: 100% !important; margin-bottom: 6px !important; box-shadow: none !important; }
.stButton>button:hover { background: rgb(0, 120, 220) !important; border-color: rgb(0, 180, 255) !important; transform: none !important; }
.stButton>button[kind="primary"] { background: linear-gradient(135deg, rgb(0, 140, 255), rgb(0, 90, 200)) !important; border: none !important; }
.stTextInput>div>div>input, .stTextArea>div>div>textarea { background: rgb(8, 12, 30) !important; color: white !important; border-radius: 12px !important; border: 1px solid rgb(45, 70, 130) !important; }
[data-testid="stSidebar"] { background: rgb(6, 9, 24) !important; border-right: 1px solid rgb(30, 45, 90); }
.chat-user { background: rgb(15, 30, 70) !important; border: 1px solid rgb(50, 80, 150) !important; border-radius: 16px !important; padding: 13px 15px !important; margin: 8px 0px 8px 12px !important; font-size: 14px !important; color: white !important; }
.chat-ai { background: rgb(10, 16, 38) !important; border: 1px solid rgb(35, 55, 110) !important; border-radius: 16px !important; padding: 13px 15px !important; margin: 8px 12px 8px 0px !important; font-size: 14px !important; color: rgb(230,238,255) !important; }
.chat-label { font-size: 10px !important; font-weight: 800 !important; color: rgb(0, 190, 255) !important; margin-bottom: 5px !important; letter-spacing: 1.2px !important; }
.login-box { background: linear-gradient(180deg, rgb(10, 25, 70), rgb(6, 9, 24)) !important; border: 1px solid rgb(45, 70, 130) !important; border-radius: 22px !important; padding: 28px 22px !important; text-align: center !important; }
.login-box h1 { font-size: 36px !important; margin: 0px !important; }
.login-box p { font-size: 14px !important; color: rgb(180, 200, 240) !important; }
.stats-row { display: flex !important; gap: 8px !important; margin-bottom: 12px !important; }
.stat-card { flex: 1 !important; background: rgb(10, 16, 38) !important; border: 1px solid rgb(35, 55, 110) !important; border-radius: 14px !important; padding: 12px 4px !important; text-align: center !important; }
.stat-card b { display: block !important; font-size: 20px !important; color: white !important; }
.stat-card span { font-size: 11px !important; color: rgb(170, 195, 240) !important; }
.latest-box { background: linear-gradient(135deg, rgb(12, 35, 90), rgb(8, 18, 50)) !important; border: 1px solid rgb(0, 180, 255) !important; border-radius: 16px !important; padding: 16px !important; margin-bottom: 12px !important; }
div[data-testid="stSegmentedControl"] { background: rgb(10, 16, 38) !important; border: 1px solid rgb(35, 55, 110) !important; border-radius: 14px !important; padding: 4px !important; }
div[data-testid="stSegmentedControl"] button { border-radius: 10px !important; font-weight: 600 !important; font-size: 13px !important; }
div[data-testid="stSegmentedControl"] button[aria-checked="true"] { background: rgb(0, 140, 255) !important; color: white !important; }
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
if "nav" not in st.session_state:
    st.session_state.nav = "Chat"
if "brain" not in st.session_state:
    st.session_state.brain = "LLM Bot"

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
        st.toast("Old chat saved. New chat started.")

def go_to_chat():
    st.session_state.current_page = "Chat"
    st.session_state.nav = "Chat"
    st.rerun()

def ask_and_show(question):
    if question not in st.session_state.search_history:
        st.session_state.search_history.insert(0, question)
        st.session_state.search_history = st.session_state.search_history[:8]
    st.session_state.chat.append({"role": "user", "content": question})
    with st.spinner("Thinking..."):
        ans = ask_ai(question)
    st.session_state.chat.append({"role": "assistant", "content": ans})
    st.session_state.last_answer = ans
    st.session_state.analytics["questions"] += 1
    st.session_state.analytics["xp"] += 5
    st.session_state.current_page = "Chat"
    st.session_state.nav = "Chat"
    st.rerun()

def on_nav_change():
    new_nav = st.session_state.nav
    st.session_state.current_page = new_nav
    if new_nav == "PDF Chat":
        st.session_state.bot_mode = "RAG Bot (PDF)"
        st.session_state.brain = "RAG Bot (PDF)"
    if new_nav == "Chat":
        st.session_state.bot_mode = "LLM Bot"
        st.session_state.brain = "LLM Bot"

def on_brain_change():
    new_brain = st.session_state.brain
    st.session_state.bot_mode = new_brain
    if new_brain == "RAG Bot (PDF)":
        st.session_state.current_page = "PDF Chat"
        st.session_state.nav = "PDF Chat"
    else:
        st.session_state.current_page = "Chat"
        st.session_state.nav = "Chat"

def show_chat_reversed():
    st.markdown("### Latest Answer - On Top")
    st.caption("Newest is on top, old is below.")
    if not st.session_state.chat:
        st.markdown("<div class='card'><p>No chat yet. Ask a question above.</p><p>Try: Teach Me Gen AI / Teach Me Python</p></div>", unsafe_allow_html=True)
        return
    reversed_chat = list(reversed(st.session_state.chat))
    for idx, msg in enumerate(reversed_chat):
        if msg["role"] == "user":
            st.markdown(f"<div class='chat-user'><div class='chat-label'>YOU</div>{msg['content']}</div>", unsafe_allow_html=True)
        else:
            if idx == 0:
                st.markdown(f"<div class='latest-box'><div class='chat-label'>LATEST ANSWER - {st.session_state.model_name}</div>{msg['content']}</div>", unsafe_allow_html=True)
                c1, c2, c3 = st.columns(3)
                with c1:
                    if st.button("Copy Answer", key=f"copy_{idx}"):
                        st.toast("Long press on answer to copy.")
                with c2:
                    if st.button("Save to Favourites", key=f"fav_{idx}"):
                        st.session_state.favourites.append(msg['content'][:100])
                        st.success("Saved!")
                with c3:
                    if st.button("Listen", key=f"listen_{idx}"):
                        audio_bytes = speak_text_fast(msg['content'])
                        if audio_bytes:
                            autoplay_audio(audio_bytes)
            else:
                st.markdown(f"<div class='chat-ai'><div class='chat-label'>NEURODOCS AI</div>{msg['content']}</div>", unsafe_allow_html=True)

if not st.session_state.user:
    st.markdown("<div class='login-box'><div class='pro-badge'>PROFESSIONAL AI</div><h1>NeuroDocs AI</h1><p>Learn Anything, From Anywhere<br>Your Personal AI Study Buddy<br><br>Unlimited Questions - YouTube Summary - PDF Chat - Mock Test - Flashcards - Study Plan</p></div>", unsafe_allow_html=True)
    st.markdown("<div class='spacer'></div>", unsafe_allow_html=True)
    if st.button("One Click Login - Direct Entry", key="direct_login_btn_main", use_container_width=True, type="primary"):
        st.session_state.user = "Viraj"
        st.session_state.goal = "Top in Exam"
        st.success("Welcome Viraj! API Key Active")
        time.sleep(0.5)
        st.rerun()
    st.markdown("<p style='text-align:center;opacity:0.7'>— OR —</p>", unsafe_allow_html=True)
    lc1, lc2 = st.columns([1.2, 1])
    with lc1:
        st.markdown("<div class='card'><h2>Welcome Back</h2><p>Login to start your study journey. New here? Same form will create your account in 10 seconds.</p></div>", unsafe_allow_html=True)
        name = st.text_input("Your Name", placeholder="e.g. Viraj", key="login_name_input")
        pin = st.text_input("Create Any Password", type="password", placeholder="e.g. mysecret123", key="login_pin_input")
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
    with lc2:
        st.markdown("<div class='card-royal'><h2>What You Get</h2><p>Unlimited Questions<br>YouTube Summary<br>PDF Chat with RAG<br>Mock Test + Timer<br>7-Day Study Plan<br>Flashcards<br>Previous Chats Saved<br>Daily Goal + XP Points</p></div>", unsafe_allow_html=True)
    st.stop()

level = "Beginner"
xp = st.session_state.analytics["xp"]
if xp >= 100:
    level = "Advanced"
elif xp >= 50:
    level = "Intermediate"
elif xp >= 20:
    level = "Learning"
xp_percent = min(int((xp % 100) / 100 * 100), 100)
st.markdown(f"<div class='top-bar'><div><h1>NeuroDocs AI</h1><p>Welcome back, <b>{st.session_state.user}</b> - Level: {level} - Goal: {st.session_state.goal}</p></div><div class='pro-badge'>PRO</div></div>", unsafe_allow_html=True)
a_real = st.session_state.analytics
stats_html = "<div class='stats-row'><div class='stat-card'><b>" + str(a_real["questions"]) + "</b><span>Questions</span></div><div class='stat-card'><b>" + str(a_real["quizzes"]) + "</b><span>Quizzes</span></div><div class='stat-card'><b>" + str(a_real["streak"]) + "d</b><span>Streak</span></div><div class='stat-card'><b>" + str(a_real["xp"]) + "</b><span>XP</span></div></div>"
st.markdown(stats_html, unsafe_allow_html=True)
st.progress(xp_percent / 100)
st.caption(f"XP Progress: {xp} / 100 - {xp_percent}% to next level")
challenges = [
    {"q": "What is Python? Explain in 3 lines.", "topic": "Python"},
    {"q": "What is Gen AI? Give 2 examples.", "topic": "Gen AI"},
    {"q": "What is RAG? Explain simply.", "topic": "RAG"},
    {"q": "What is LLM? Explain simply.", "topic": "LLM"},
]
day_chal = challenges[a_real["questions"] % len(challenges)]
st.markdown(f"<div class='gold-card'><b>Daily Challenge:</b> {day_chal['q']}<br><span style='font-size:12px;opacity:0.8'>Complete it and get +10 XP</span></div>", unsafe_allow_html=True)
if st.button("Take Daily Challenge", key="daily_chal_btn"):
    ask_and_show(day_chal["q"] + " This is my daily challenge, give answer and give me next challenge also.")

with st.sidebar:
    st.markdown("## Hi, " + str(st.session_state.user))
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
        st.success("Active Key Ready - " + ("Manual Key" if st.session_state.manual_key.strip() else "Secret Key"))
    else:
        st.error("No Key Found")
    st.caption("If Secret key is not working, paste your own Groq key below. It will work instantly.")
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
    bot_pick = st.radio("Bot Mode", ["LLM Bot", "RAG Bot (PDF)"], index=0 if st.session_state.bot_mode == "LLM Bot" else 1, key="sidebar_bot_radio")
    if bot_pick != st.session_state.bot_mode:
        st.session_state.bot_mode = bot_pick
        st.session_state.brain = bot_pick
        st.session_state.current_page = "PDF Chat" if bot_pick == "RAG Bot (PDF)" else "Chat"
        st.session_state.nav = st.session_state.current_page
        st.rerun()
    model_pick = st.radio("AI Model", ["GPT-OSS-120B - Most Powerful", "GPT-OSS-20B - Fast"], index=0 if "120b" in st.session_state.model_name else 1, key="sidebar_model_radio")
    st.session_state.model_name = "openai/gpt-oss-120b" if "120B" in model_pick else "openai/gpt-oss-20b"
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
                ask_and_show(h)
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
        st.session_state.nav = "Chat"
        st.rerun()
    for idx, sess in enumerate(st.session_state.chat_sessions):
        col_a, col_b = st.columns([4, 1])
        with col_a:
            if st.button(sess["title"][:28], key="open_" + str(idx), use_container_width=True):
                save_current_session()
                st.session_state.chat = list(sess["messages"])
                st.session_state.current_session_idx = idx
                st.session_state.current_page = "Chat"
                st.session_state.nav = "Chat"
                st.rerun()
        with col_b:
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

# Navigation - One Line Only - Segmented Control - Never Vertical
st.markdown("### Navigate")
st.segmented_control("Navigate", ["Chat", "Tools", "PDF Chat", "Videos"], key="nav", default=st.session_state.current_page, on_change=on_nav_change)
st.markdown("### Choose Your Brain")
st.segmented_control("Brain", ["LLM Bot", "RAG Bot (PDF)"], key="brain", default=st.session_state.bot_mode, on_change=on_brain_change)
st.markdown(f"<div class='tip-box'>You are on: <b>{st.session_state.current_page}</b> | Bot: <b>{st.session_state.bot_mode}</b> | Model: <b>{st.session_state.model_name}</b></div>", unsafe_allow_html=True)

if st.session_state.current_page == "Chat":
    st.markdown("**Quick Ask - Tap and Get Answer Instantly:**")
    # Teach Me Gen AI - Fixed - Direct working button
    if st.button("Teach Me Gen AI - Full Roadmap", key="quick_genai_teach_btn", type="primary", use_container_width=True):
        ask_and_show("Teach me Gen AI from zero to advanced. Give full roadmap: Python, Machine Learning, Deep Learning, LLM, RAG, Projects, Portfolio, Job. Step by step, simple English, with examples.")
    if st.button("How to Become Gen AI Engineer?", key="quick_genai_btn", use_container_width=True):
        ask_and_show("How to become a Gen AI Engineer? Give full roadmap from beginner to advanced with Python, ML, LLM, RAG, projects, portfolio and job tips. Simple and step by step.")
    if st.button("Teach Me Python - Beginner to Advanced", key="quick_python_btn", use_container_width=True):
        ask_and_show("Teach me Python from zero. Start with basics, give examples, make it easy for beginner. Give day 1 to day 7 plan.")
    if st.button("How to Learn AI in 30 Days?", key="quick_ai30_btn", use_container_width=True):
        ask_and_show("How to learn AI in 30 days? Give day by day plan for beginner.")
    if st.button("What is ChatGPT and LLM?", key="quick_llm_btn", use_container_width=True):
        ask_and_show("What is ChatGPT and LLM? Explain in simple English with real life example.")
    if st.button("Teach Me JavaScript", key="quick_js_btn", use_container_width=True):
        ask_and_show("Teach me JavaScript from zero with simple examples.")
    if st.button("How to Get Job in AI?", key="quick_job_btn", use_container_width=True):
        ask_and_show("How to get a job in AI and Gen AI? Give skills, projects, portfolio and interview tips.")
    if st.button("What is RAG?", key="quick_rag_btn", use_container_width=True):
        ask_and_show("What is RAG in AI? Explain in simple English with example of PDF chat.")
    if st.button("Teach Me Machine Learning", key="quick_ml_btn", use_container_width=True):
        ask_and_show("Teach me Machine Learning from zero in simple English with examples.")
    st.divider()
    st.markdown("### Chat and Speak - On Top")
    st.markdown("<div class='card'><b>Type or Speak Your Question Below</b><br>Your question will go up, AI answer will come on top.</div>", unsafe_allow_html=True)
    user_q = st.text_input("Ask anything... e.g. Teach me Gen AI", key="main_chat_input_main")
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
                st.warning("Voice not understood. Please speak again.")
    top1, top2 = st.columns([2, 1])
    with top1:
        send_clicked = st.button("Send / Ask", key="send_chat_btn_main", use_container_width=True, type="primary")
    with top2:
        speak_clicked = st.button("Listen Last Answer", key="speak_last_btn_main_top")
    if send_clicked:
        if user_q.strip():
            if user_q not in st.session_state.search_history:
                st.session_state.search_history.insert(0, user_q)
            st.session_state.chat.append({"role": "user", "content": user_q})
            with st.spinner("Thinking..."):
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
            st.info("First ask a question, then press Listen.")
    st.divider()
    show_chat_reversed()

if st.session_state.current_page == "Tools":
    st.markdown("### All Tools")
    st.markdown("<div class='card'><b>How it works:</b> Write any topic like Python, Gen AI, LLM below. Then press any tool button. Answer will go directly to Chat page on top. No scroll needed.</div>", unsafe_allow_html=True)
    topic = st.text_input("Write Topic - e.g. Python, Gen AI, LLM", placeholder="Type Python and press any button...", key="tool_topic_input_main", value=st.session_state.tool_topic)
    st.session_state.tool_topic = topic
    if topic.strip():
        st.success(f"Topic Selected: {topic} - Now press any button below, answer will come in Chat on top.")
    else:
        st.info("First write a topic. Example: Gen AI")
    st.markdown("**Main 6 Tools:**")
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
            go_to_chat()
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
            go_to_chat()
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
            go_to_chat()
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
            go_to_chat()
    with t5:
        if st.button("Flashcards", key="tool_flash_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Python"
            with st.spinner("Making Flashcards..."):
                ans = ask_ai(f"Make 8 flashcards on {use_topic}. Format: Q: ... A: ... Simple English.")
            st.session_state.chat.append({"role": "user", "content": f"Make Flashcards on {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Flashcards - {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            st.session_state.analytics["xp"] += 8
            go_to_chat()
    with t6:
        if st.button("Mind Map", key="tool_mind_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Gen AI"
            with st.spinner("Making Mind Map..."):
                ans = ask_ai(f"Make mind map for {use_topic} in tree format with branches. Simple English.")
            st.session_state.chat.append({"role": "user", "content": f"Make Mind Map of {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Mind Map - {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            st.session_state.analytics["xp"] += 8
            go_to_chat()
    st.markdown("**Extra Tools:**")
    t7, t8, t9 = st.columns(3)
    with t7:
        if st.button("Teach Me This Topic", key="tool_teach_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Gen AI"
            with st.spinner(f"Teaching {use_topic}..."):
                ans = ask_ai(f"Teach me {use_topic} from zero in simple English with examples, step by step. Like a friendly teacher.")
            st.session_state.chat.append({"role": "user", "content": f"Teach me {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Learn {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            st.session_state.analytics["xp"] += 10
            go_to_chat()
    with t8:
        if st.button("Interview Questions", key="tool_interview_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Gen AI"
            with st.spinner("Making Interview Questions..."):
                ans = ask_ai(f"Make 10 interview questions and answers on {use_topic} for fresher job. Simple English.")
            st.session_state.chat.append({"role": "user", "content": f"Interview Questions on {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Interview Q&A - {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            st.session_state.analytics["xp"] += 10
            go_to_chat()
    with t9:
        if st.button("Project Ideas", key="tool_project_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Python"
            with st.spinner("Making Project Ideas..."):
                ans = ask_ai(f"Give 5 best project ideas on {use_topic} for portfolio to get job. With steps and tools. Simple English.")
            st.session_state.chat.append({"role": "user", "content": f"Project Ideas on {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Project Ideas - {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            st.session_state.analytics["xp"] += 10
            go_to_chat()
    st.markdown("**New Functions:**")
    n1, n2, n3 = st.columns(3)
    with n1:
        if st.button("Mock Test - 5 MCQs", key="tool_mock_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Gen AI"
            with st.spinner("Making Mock Test..."):
                ans = ask_ai(f"Make a mock test of 5 MCQs on {use_topic} with timer 5 minutes. Give questions, options, and answers at end. Simple English.")
            st.session_state.chat.append({"role": "user", "content": f"Mock Test on {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Mock Test - {use_topic} - 5 Minutes**\n\n{ans}"})
            st.session_state.last_answer = ans
            st.session_state.analytics["xp"] += 12
            go_to_chat()
    with n2:
        if st.button("Code Explainer", key="tool_code_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Python function"
            with st.spinner("Explaining Code..."):
                ans = ask_ai(f"Explain code concept {use_topic} in simple English line by line with example.")
            st.session_state.chat.append({"role": "user", "content": f"Explain Code: {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Code Explainer - {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            go_to_chat()
    with n3:
        if st.button("Resume Builder", key="tool_resume_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Gen AI Engineer"
            with st.spinner("Making Resume..."):
                ans = ask_ai(f"Make a professional resume template for {use_topic} fresher. Include Summary, Skills, Projects, Education, Contact. Simple English.")
            st.session_state.chat.append({"role": "user", "content": f"Make Resume for {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Resume - {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            go_to_chat()
    n4, n5, n6 = st.columns(3)
    with n4:
        if st.button("Grammar Fixer", key="tool_grammar_btn_main"):
            use_topic = topic.strip() if topic.strip() else "My English sentence"
            with st.spinner("Fixing Grammar..."):
                ans = ask_ai(f"Fix grammar and make this sentence better in simple English: {use_topic}. Show original, corrected, and why.")
            st.session_state.chat.append({"role": "user", "content": f"Fix Grammar: {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Grammar Fix**\n\n{ans}"})
            st.session_state.last_answer = ans
            go_to_chat()
    with n5:
        if st.button("Essay Writer", key="tool_essay_btn_main"):
            use_topic = topic.strip() if topic.strip() else "My School"
            with st.spinner("Writing Essay..."):
                ans = ask_ai(f"Write a simple 200 word essay on {use_topic} in Simple English for school student.")
            st.session_state.chat.append({"role": "user", "content": f"Write Essay on {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Essay - {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            go_to_chat()
    with n6:
        if st.button("Career Counselor", key="tool_career_btn_main"):
            use_topic = topic.strip() if topic.strip() else "Gen AI"
            with st.spinner("Making Career Plan..."):
                ans = ask_ai(f"I want to build career in {use_topic}. Give full career plan: what to learn, what jobs, salary, skills, roadmap. Simple English.")
            st.session_state.chat.append({"role": "user", "content": f"Career Plan for {use_topic}"})
            st.session_state.chat.append({"role": "assistant", "content": f"**Career Plan - {use_topic}**\n\n{ans}"})
            st.session_state.last_answer = ans
            go_to_chat()
    st.divider()
    st.markdown("### YouTube Summary")
    yt_link = st.text_input("Paste YouTube Link", placeholder="https://youtube.com/watch?v=...", key="yt_link_input_main")
    if st.button("Get YouTube Summary + Quiz + Notes", key="yt_summary_btn_main", use_container_width=True, type="primary"):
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
                go_to_chat()

if st.session_state.current_page == "PDF Chat":
    st.markdown("### PDF Chat - RAG Bot Active")
    st.markdown("<div class='card-royal'><h3>You Are In PDF Section</h3><p>You tapped RAG, so you are now here. Upload PDF, build brain, then ask questions only from your PDF. All in one place.</p></div>", unsafe_allow_html=True)
    st.markdown(f"**Current Document:** {st.session_state.doc_name}")
    st.markdown("<div class='card'><b>Step 1:</b> Upload PDF &nbsp;|&nbsp; <b>Step 2:</b> Build Brain &nbsp;|&nbsp; <b>Step 3:</b> Ask Question Below</div>", unsafe_allow_html=True)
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
    rag_q = st.text_input("Ask question from PDF...", key="rag_q_input_main", placeholder="e.g. What is in this PDF? Summarize page 1")
    rag1, rag2 = st.columns([2, 1])
    with rag1:
        rag_ask = st.button("Ask From PDF", key="rag_ask_btn_main", type="primary")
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
            st.success("Answer is on top!")
            st.rerun()
    if rag_speak:
        if st.session_state.last_answer:
            audio_bytes = speak_text_fast(st.session_state.last_answer)
            if audio_bytes:
                autoplay_audio(audio_bytes)
    st.divider()
    show_chat_reversed()
    if st.button("Go Back to Chat (LLM)", key="pdf_back_chat_btn"):
        st.session_state.current_page = "Chat"
        st.session_state.nav = "Chat"
        st.session_state.bot_mode = "LLM Bot"
        st.session_state.brain = "LLM Bot"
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
        st.markdown(f"<div class='card'><h3>{video['title']}</h3><p>{video['desc']} | Tag: {video['tag']}</p></div>", unsafe_allow_html=True)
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
                go_to_chat()
        with vc3:
            if st.button("Quiz", key=f"video_quiz_{i}_{vid_id}"):
                with st.spinner("Making Quiz..."):
                    ans = ask_ai(f"Make 5 MCQs on {video['title']} with options and answers. Simple English.")
                st.session_state.chat.append({"role": "user", "content": f"Quiz on {video['title']}"})
                st.session_state.chat.append({"role": "assistant", "content": f"**Quiz - {video['title']}**\n\n{ans}"})
                st.session_state.last_answer = ans
                st.session_state.analytics["quizzes"] += 1
                st.session_state.analytics["xp"] += 10
                go_to_chat()
    if st.session_state.selected_video:
        st.divider()
        st.markdown("### Now Playing")
        st.video(st.session_state.selected_video)
st.divider()
st.markdown("<p style='text-align:center;opacity:0.6;font-size:12px'>Made with Love by Viraj & Swapnil - D.R High School, Nandurbar | NeuroDocs AI - 2026 | Professional Dark Theme</p>", unsafe_allow_html=True)
