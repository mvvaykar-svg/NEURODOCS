import streamlit as st
import time, os, requests, base64, re, sqlite3, hashlib, html
from io import BytesIO
from src.brain import build_brain_from_docs, load_saved_brain
from src.memory import init_db, load_chat, clear_memory
from langchain_community.document_loaders import PyPDFLoader

st.set_page_config(page_title="NeuroDocs AI", page_icon="🧠", layout="wide")
SECRET_KEY = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
st.session_state.setdefault("manual_key", "")
GROQ_KEY = st.session_state.manual_key.strip() or SECRET_KEY or os.environ.get("GROQ_API_KEY", "")

db = sqlite3.connect("users.db", check_same_thread=False)
db.execute("CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, pin TEXT)")

def clean(t):
    return re.sub(r'\s+', ' ', re.sub(r'[^A-Za-z0-9\s.,?!]', ' ', t)).strip()[:1200]

def build_prompt(q, ctx=""):
    s = st.session_state
    detail = {1:"1 line",2:"short",3:"detail",4:"very detail with example",5:"full chapter with headings"}[s.detail]
    lang = "very simple English" if s.lang == "Simple English" else "English"
    if s.bot_mode == "LLM Bot":
        return f"You are NeuroDocs AI, a professional tutor. No emojis. Style: {s.mode}. Detail: {detail}. Language: {lang}. Question: {q}"
    return f"You are NeuroDocs AI RAG assistant. Answer ONLY from Context. If not found, say Not found in your document. No emojis. Detail: {detail}. Language: {lang}. Context: {ctx} Question: {q}"

def call_groq(prompt):
    if not GROQ_KEY:
        return "API Key not found. Add GROQ_API_KEY in Secrets or type key in Sidebar."
    h = {"Authorization": f"Bearer {GROQ_KEY}", "Content-Type": "application/json"}
    for model in [st.session_state.model_name, "openai/gpt-oss-20b"]:
        try:
            r = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=h,
                json={"model": model, "messages": [{"role": "user", "content": prompt}],
                      "temperature": st.session_state.temperature, "max_tokens": 2000}, timeout=90)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            return "Error: " + str(e)[:200]
    return "Model is busy. Try again."

def transcribe(audio):
    try:
        r = requests.post("https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {GROQ_KEY}"},
            files={"file": ("voice.wav", audio, "audio/wav")},
            data={"model": "whisper-large-v3", "language": "en"}, timeout=30)
        return r.json().get("text", "") if r.status_code == 200 else ""
    except:
        return ""

def speak(text):
    try:
        from gtts import gTTS
        buf = BytesIO(); gTTS(text=clean(text), lang="en").write_to_fp(buf); buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode()
        st.markdown(f"<audio autoplay='true'><source src='data:audio/mp3;base64,{b64}' type='audio/mp3'></audio>", unsafe_allow_html=True)
    except:
        st.warning("Voice failed.")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&display=swap');
:root{--m:#2563eb;--red:#ef4444}
.stApp{background:#050505!important;background-image:radial-gradient(600px 300px at 15% 0%,rgba(37,99,235,.35),transparent 60%),radial-gradient(600px 300px at 85% 0%,rgba(239,68,68,.28),transparent 60%)!important;font-family:'Space Grotesk',sans-serif}
header[data-testid="stHeader"]{background:transparent!important}
.block-container{padding-top:20px!important;max-width:900px!important}
h1,h2,h3,.section-title{color:#fff!important;font-weight:700!important}
.stApp p,.stApp label,.stApp li{color:#e5e7eb!important}
div[data-testid="stVerticalBlock"]{gap:6px!important}
.board{background:linear-gradient(135deg,#0b1220,#111827);border:1px solid #2563eb;border-radius:24px;padding:32px 24px;box-shadow:0 0 40px rgba(37,99,235,.35);margin-bottom:12px}
.stApp .board *{color:#fff!important}
.board h1{font-size:48px!important;margin:0!important}
.board .sub{opacity:.75;margin:8px 0 14px}
.chip{display:inline-block;font-size:12px;padding:5px 11px;margin:0 6px 6px 0;border:1px solid #ffffff55;border-radius:999px}
.bbanner{background:#111827;border-left:6px solid var(--red);border-radius:12px;padding:10px 14px;margin:8px 0}
.stApp .bbanner *{color:#fff!important}
div[data-testid="stHorizontalBlock"]{display:flex!important;flex-wrap:nowrap!important;gap:3px!important;background:#1f2937!important;border-radius:999px!important;padding:3px!important;margin-bottom:4px!important}
div[data-testid="stColumn"]{flex:1 1 0%!important;min-width:0!important;padding:0!important}
.stButton>button{background:#fff!important;border:none!important;border-radius:999px!important;min-height:38px!important;padding:6px 10px!important;width:100%!important;box-shadow:none!important;font-size:13px!important;font-weight:600!important}
.stApp .stButton>button *{color:#111827!important}
.stButton>button[kind="primary"]{background:var(--m)!important}
.stApp .stButton>button[kind="primary"] *{color:#fff!important}
div[data-testid="stHorizontalBlock"] .stButton>button{background:transparent!important}
div[data-testid="stHorizontalBlock"] .stButton>button *{color:#e5e7eb!important}
div[data-testid="stHorizontalBlock"] .stButton>button[kind="primary"]{background:var(--m)!important}
div[data-testid="stHorizontalBlock"] .stButton>button[kind="primary"] *{color:#fff!important}
.card{background:#fff!important;border-left:6px solid var(--m)!important;border-radius:16px!important;padding:14px 16px!important;margin-bottom:8px!important;line-height:1.6!important}
.card.red{border-left-color:var(--red)!important}
.stApp .card *{color:#111827!important}
.section-title{font-size:22px;margin:18px 0 2px}
.section-sub{font-size:13px;color:#9ca3af!important;margin-bottom:8px}
.chat-user{max-width:85%;margin:8px 0 4px auto;padding:10px 14px;border-radius:16px 16px 4px 16px;background:var(--m);line-height:1.6}
.stApp .chat-user,.stApp .chat-user *{color:#fff!important}
.chat-ai{background:#fff;border-left:6px solid var(--red);border-radius:16px;padding:14px 16px;margin-bottom:8px;line-height:1.6}
.stApp .chat-ai *{color:#111827!important}
.chat-label{font-size:11px;letter-spacing:2px;opacity:.65}
.stats{display:flex;gap:8px;margin-bottom:10px}
.stat{flex:1;background:#fff;border-radius:14px;padding:10px 2px;text-align:center}
.stat b{display:block;font-size:22px;color:#111827!important}
.stat span{font-size:11px;color:#555!important}
.stTextInput input,.stTextArea textarea{background:#fff!important;color:#111827!important;border:none!important;border-radius:12px!important}
[data-testid="stSidebar"]{background:#0a0a0a!important;border-right:2px solid var(--m)!important}
[data-testid="stSidebar"] *{color:#fff!important}
[data-testid="stSidebar"] input{background:#fff!important;color:#111827!important}
[data-testid="stSidebar"] .stButton>button{background:#1f2937!important}
[data-testid="stSidebar"] .stButton>button *{color:#fff!important}
.pcard{display:flex;gap:12px;align-items:center;background:#111827;border:1px solid #2563eb;border-radius:16px;padding:12px}
.avatar{width:48px;height:48px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:22px;font-weight:700;background:linear-gradient(135deg,var(--m),var(--red));color:#fff!important}
hr{border-color:#374151!important;margin:10px 0!important}
</style>
""", unsafe_allow_html=True)

def board(title, sub, chips):
    c = "".join(f"<span class='chip'>{html.escape(x)}</span>" for x in chips)
    return f"<div class='board'><h1>{html.escape(title)}</h1><div class='sub'>{html.escape(sub)}</div>{c}</div>"

def seg(key, options, per_row=None):
    per_row = per_row or len(options)
    cur = st.session_state.get(key, options[0])
    if cur not in options: cur = options[0]
    st.session_state[key] = cur
    for r in range(0, len(options), per_row):
        row = options[r:r+per_row]
        for col, o in zip(st.columns(len(row), gap="small"), row):
            with col:
                if st.button(o, key=f"{key}_{o}", type="primary" if o == cur else "secondary", use_container_width=True):
                    st.session_state[key] = o; st.rerun()
    return st.session_state[key]

defaults = {"user": None, "goal": "Top in Exam", "bot_mode": "LLM Bot", "current_page": "Chat",
  "model_name": "openai/gpt-oss-120b", "mode": "Simple Explain", "detail": 3, "lang": "Simple English",
  "temperature": 0.7, "pending_q": "", "last_answer": "", "doc_name": "No Document",
  "search_history": [], "favourites": [], "chat_sessions": [], "current_session_idx": None,
  "analytics": {"questions": 0, "quizzes": 0, "streak": 1, "xp": 0}, "selected_video": ""}
for k, v in defaults.items(): st.session_state.setdefault(k, v)
if "chat" not in st.session_state:
    init_db(); st.session_state.chat = load_chat()
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = load_saved_brain()

def ask(q, ctx=""):
    return call_groq(build_prompt(q, ctx))

def set_pending(q):
    st.session_state.pending_q = q
    st.session_state.current_page = "Chat"; st.session_state.bot_mode = "LLM Bot"
    st.session_state.pop("brain_sel", None); st.session_state.pop("nav_sel", None); st.rerun()

def show_chat():
    st.markdown("### Chat")
    if not st.session_state.chat:
        st.markdown("<div class='card'>No chat yet. Ask a question above.</div>", unsafe_allow_html=True); return
    for m in reversed(st.session_state.chat):
        if m["role"] == "user":
            st.markdown(f"<div class='chat-user'><div class='chat-label'>YOU</div>{html.escape(m['content'])}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='chat-ai'><div class='chat-label'>NEURODOCS AI</div>{html.escape(m['content'])}</div>", unsafe_allow_html=True)

if st.session_state.pending_q and st.session_state.user:
    q = st.session_state.pending_q; st.session_state.pending_q = ""
    if q not in st.session_state.search_history: st.session_state.search_history.insert(0, q)
    st.session_state.chat.append({"role": "user", "content": q})
    with st.spinner("Thinking..."): ans = ask(q)
    st.session_state.chat.append({"role": "assistant", "content": ans})
    st.session_state.last_answer = ans
    st.session_state.analytics["questions"] += 1; st.session_state.analytics["xp"] += 5
    st.rerun()

if not st.session_state.user:
    st.markdown(board("NeuroDocs AI", "Learn anything, from anywhere. Your personal AI study buddy.",
        ["Unlimited questions", "PDF chat (RAG)", "Mock tests", "Flashcards", "Study plan"]), unsafe_allow_html=True)
    if st.button("One Click Login - Direct Entry", type="primary", use_container_width=True):
        st.session_state.user = "Viraj"; st.rerun()
    st.markdown("<p style='text-align:center'>— OR —</p>", unsafe_allow_html=True)
    name = st.text_input("Your Name", placeholder="e.g. Viraj")
    pin = st.text_input("Create Any Password", type="password")
    goal = seg("login_goal", ["Top in Exam", "Learn Coding", "Board Exam", "Competitive Exam", "Learn English", "Become Gen AI Engineer"], per_row=2)
    if st.button("Login or Signup - It is FREE", use_container_width=True):
        if name.strip() and pin.strip():
            hashed = hashlib.sha256(pin.strip().encode()).hexdigest()
            row = db.execute("SELECT * FROM users WHERE name=?", (name.strip(),)).fetchone()
            if row and row[1] != hashed:
                st.error("Wrong Password.")
            else:
                if not row:
                    db.execute("INSERT INTO users VALUES (?,?)", (name.strip(), hashed)); db.commit()
                st.session_state.user = name.strip(); st.session_state.goal = goal; st.rerun()
        else:
            st.warning("Enter Name and Password")
    st.success("API Key Active") if GROQ_KEY else st.warning("API Key not found.")
    st.markdown("<div class='card'><b>What You Get</b><br>Unlimited Questions, YouTube Summary, PDF Chat, Mock Test, Study Plan, Flashcards, XP Points</div>", unsafe_allow_html=True)
    st.stop()

xp = st.session_state.analytics["xp"]
level = "Advanced" if xp >= 100 else "Intermediate" if xp >= 50 else "Learning" if xp >= 20 else "Beginner"
st.markdown(board("NeuroDocs AI", f"Welcome back, {st.session_state.user}!",
    [f"Brain: {'LLM' if st.session_state.bot_mode=='LLM Bot' else 'RAG'}", f"Level: {level}", f"Goal: {st.session_state.goal}", f"XP: {xp}"]), unsafe_allow_html=True)
a = st.session_state.analytics
st.markdown(f"<div class='stats'><div class='stat'><b>{a['questions']}</b><span>Questions</span></div><div class='stat'><b>{a['quizzes']}</b><span>Quizzes</span></div><div class='stat'><b>{a['streak']}d</b><span>Streak</span></div><div class='stat'><b>{xp}</b><span>XP</span></div></div>", unsafe_allow_html=True)
st.progress(min(xp % 100, 100) / 100)

with st.sidebar:
    st.markdown(f"<div class='pcard'><div class='avatar'>{html.escape(st.session_state.user[:1].upper())}</div><div><b>{html.escape(st.session_state.user)}</b><br><small>{level} | XP {xp}</small></div></div>", unsafe_allow_html=True)
    if st.button("Logout", use_container_width=True):
        st.session_state.user = None; st.rerun()
    st.markdown("## API Status")
    st.success("Active Key Ready") if GROQ_KEY else st.error("No Key Found")
    manual = st.text_input("Manual Groq Key", type="password", value=st.session_state.manual_key, placeholder="gsk_...")
    if manual != st.session_state.manual_key:
        st.session_state.manual_key = manual; st.rerun()
    st.markdown("[Get Free Groq Key](https://console.groq.com)")
    st.markdown("## AI Settings")
    st.session_state.model_name = "openai/gpt-oss-120b" if seg("sb_model", ["120B", "20B"]) == "120B" else "openai/gpt-oss-20b"
    st.session_state.mode = {"Simple":"Simple Explain","Story":"Story Mode","Exam":"Exam Mode","Fun":"Funny Mode"}[seg("sb_style", ["Simple","Story","Exam","Fun"])]
    st.session_state.detail = int(seg("sb_detail", ["1","2","3","4","5"]))
    st.session_state.lang = "Simple English" if seg("sb_lang", ["Simple","English"]) == "Simple" else "English"
    st.session_state.temperature = {"Precise":0.2,"Balanced":0.7,"Creative":1.0}[seg("sb_temp", ["Precise","Balanced","Creative"])]
    st.markdown("## History")
    for h in st.session_state.search_history[:5]:
        if st.button(h[:30], key="hist_"+h[:20]): set_pending(h)
    if st.button("New Chat", use_container_width=True):
        st.session_state.chat = []; clear_memory(); st.rerun()

rag = st.session_state.bot_mode != "LLM Bot"
st.markdown(f"<div class='bbanner'><b>{'RAG brain on' if rag else 'LLM brain on'}</b> — {'Answers only from your PDF.' if rag else 'Ask anything, no file needed.'}</div>", unsafe_allow_html=True)
brain = seg("brain_sel", ["🤖 LLM", "📄 RAG"])
if brain == "🤖 LLM" and rag:
    st.session_state.bot_mode = "LLM Bot"; st.session_state.current_page = "Chat"; st.session_state.pop("nav_sel", None); st.rerun()
if brain == "📄 RAG" and not rag:
    st.session_state.bot_mode = "RAG Bot (PDF)"; st.session_state.current_page = "PDF Chat"; st.session_state.pop("nav_sel", None); st.rerun()
nav = seg("nav_sel", ["💬 Chat", "🛠️ Tools", "📄 PDF", "🎥 Videos"])
page = {"💬 Chat":"Chat","🛠️ Tools":"Tools","📄 PDF":"PDF Chat","🎥 Videos":"Videos"}[nav]
if page != st.session_state.current_page:
    st.session_state.current_page = page
    st.session_state.bot_mode = "RAG Bot (PDF)" if page == "PDF Chat" else "LLM Bot"
    st.session_state.pop("brain_sel", None); st.rerun()

if st.session_state.current_page == "Chat":
    st.markdown("<div class='section-title'>🔥 Trending Questions</div>", unsafe_allow_html=True)
    trending = ["Teach me Gen AI from zero - full roadmap", "How to become a Gen AI Engineer?",
      "Teach me Python from zero - Day 1 to 7", "How to learn AI in 30 days?",
      "What is ChatGPT and LLM?", "Teach me JavaScript from zero", "What is RAG? Simple example"]
    pick = seg("trend_sel", trending, per_row=1)
    if st.button("Ask This Question", type="primary", use_container_width=True):
        set_pending(pick + ". Explain step by step in simple English with examples.")
    st.markdown("### 💬 Chat and Speak")
    user_q = st.text_input("Ask anything...", key="main_q")
    audio = st.audio_input("Press mic and speak...")
    if audio is not None:
        b = audio.read()
        if len(b) > 100:
            t = transcribe(b)
            if t: set_pending(t)
            else: st.warning("Voice not understood.")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("📤 Send / Ask", type="primary", use_container_width=True):
            if user_q.strip(): set_pending(user_q.strip())
            else: st.warning("Write something first!")
    with c2:
        if st.button("🔊 Listen Last Answer", use_container_width=True):
            if st.session_state.last_answer: speak(st.session_state.last_answer)
            else: st.info("First ask a question.")
    show_chat()

if st.session_state.current_page == "Tools":
    st.markdown("<div class='section-title'>🛠️ Tools</div>", unsafe_allow_html=True)
    topic = st.text_input("Write Topic - e.g. Python, Gen AI, LLM", placeholder="Type Python...") or "Gen AI"
    tools = [
      ("📝 Make Quiz", f"Make 5 MCQs on {topic}. 4 options A,B,C,D, answers at end. Simple English."),
      ("📒 Make Notes", f"Make exam notes on {topic} with headings, definitions, examples."),
      ("🃏 Flashcards", f"Make 8 flashcards on {topic}. Format Q: A:"),
      ("🌳 Mind Map", f"Make mind map for {topic} in tree format."),
      ("👨‍🏫 Teach Me", f"Teach me {topic} from zero, simple English, step by step."),
      ("⏱️ Mock Test", f"Make mock test of 5 MCQs on {topic}, answers at end."),
      ("📄 Summary", f"Make summary of {topic} in 10 simple points."),
      ("💻 Code Explainer", f"Explain {topic} code concept line by line with example."),
      ("🎤 Interview", f"Make 10 interview Q and A on {topic} for fresher."),
      ("🚀 Projects", f"Give 5 portfolio project ideas on {topic} with steps."),
      ("📋 Resume", f"Make resume template for {topic} fresher."),
      ("🎯 Career", f"Career plan for {topic}: skills, jobs, roadmap."),
    ]
    for i, (label, prompt) in enumerate(tools):
        st.markdown(f"<div class='card {'red' if i % 2 else ''}'><b>{label}</b></div>", unsafe_allow_html=True)
        if st.button("Start: " + label, key=f"tool_{i}"): set_pending(prompt)
    st.markdown("<div class='section-title'>📅 Study Planner</div>", unsafe_allow_html=True)
    days = seg("pl_days", ["3","7","14","30"]); hours = seg("pl_hours", ["1","2","3","4"])
    goal = st.text_input("Planner Goal", placeholder="Learn Python") or topic
    if st.button("Make My Study Plan", type="primary", use_container_width=True):
        set_pending(f"Make {days}-day study plan for {goal}. {hours} hours per day. Daily tasks, revision, test. Simple English.")

if st.session_state.current_page == "PDF Chat":
    st.markdown("<div class='section-title'>📄 PDF Chat - RAG</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='card red'><b>Current Document:</b> {html.escape(st.session_state.doc_name)}<br>Step 1 Upload PDF, Step 2 Build Brain, Step 3 Ask</div>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload PDF", type=["pdf"])
    if uploaded is not None and st.button("Build Brain From PDF", type="primary"):
        with st.spinner("Reading PDF..."):
            try:
                open("temp_upload.pdf", "wb").write(uploaded.read())
                vs = build_brain_from_docs(PyPDFLoader("temp_upload.pdf").load())
                st.session_state.vectorstore = vs; st.session_state.doc_name = uploaded.name
                st.success("Brain Ready!"); st.rerun()
            except Exception as e:
                st.error("PDF Error: " + str(e)[:300])
    rag_q = st.text_input("Ask question from PDF...")
    if st.button("Ask From PDF", type="primary"):
        if not rag_q.strip(): st.warning("Write question first!")
        elif st.session_state.vectorstore is None: st.warning("Upload PDF first!")
        else:
            docs = st.session_state.vectorstore.similarity_search(rag_q, k=3)
            ctx = "\n".join(d.page_content[:1500] for d in docs)
            st.session_state.chat.append({"role": "user", "content": "[PDF] " + rag_q})
            with st.spinner("Searching in PDF..."): ans = ask(rag_q, ctx)
            st.session_state.chat.append({"role": "assistant", "content": ans})
            st.session_state.last_answer = ans; st.rerun()
    show_chat()
st.session_state.current_page == "Videos":
    st.markdown("<div class='section-title'>🎥 Learn From Videos</div>", unsafe_allow_html=True)
    videos = [
      ("How to Become Gen AI Engineer", "https://www.youtube.com/watch?v=aircAruvnKk"),
      ("Teach Me Python - Beginner to Advanced", "https://www.youtube.com/watch?v=_uQrJ0TkZlc"),
      ("What is LLM and ChatGPT?", "https://www.youtube.com/watch?v=UPBMG5EYydo"),
      ("Python for Beginners - Full Course", "https://www.youtube.com/watch?v=AA6RfgP-AHU"),
    ]
    for i, (title, url) in enumerate(videos):
        st.markdown(f"<div class='card {'red' if i % 2 else ''}'><b>{title}</b></div>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("Load", key=f"vload_{i}"): st.session_state.selected_video = url; st.rerun()
        with c2:
            if st.button("Summary", key=f"vsum_{i}"): set_pending(f"Make summary of {title} in 10 points.")
        with c3:
            if st.button("Quiz", key=f"vquiz_{i}"): set_pending(f"Make 5 MCQs on {title} with answers.")
    if st.session_state.selected_video:
        st.video(st.session_state.selected_video)


st.divider()
st.markdown("<p style='text-align:center;opacity:.6;font-size:12px'>Made by Viraj & Swapnil - D.R High School, Nandurbar<br>NeuroDocs AI - 2026</p>", unsafe_allow_html