import streamlit as st
import streamlit.components.v1 as components
import time, os, requests, base64, re, sqlite3, hashlib, html as _html
from contextlib import contextmanager
from io import BytesIO
from src.brain import build_brain_from_docs, load_saved_brain
from src.memory import init_db, load_chat, save_chat, clear_memory
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader

st.set_page_config(page_title="NeuroDocs AI", page_icon="🧠", layout="wide")

# ============================================================
#  BACKEND (unchanged)
# ============================================================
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

# ============================================================
#  THEME  -  black / white  +  red / blue
#  (no blank lines inside this string, or Streamlit breaks it)
# ============================================================
THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Manrope:wght@400;500;600;700;800&family=Caveat+Brush&family=JetBrains+Mono:wght@500&display=swap');
:root{--bg:#000;--ink:#f6f6f7;--mute:#8e8e99;--soft:#cfcfd6;--line:#25252b;--card:#08080a;--red:#ff2e3f;--blue:#3d74ff;}
html,body,[data-testid="stAppViewContainer"]{background:#000 !important;font-family:'Manrope',sans-serif !important;}
.stApp{background:radial-gradient(900px 420px at 88% -6%,rgba(61,116,255,.17),transparent 60%),radial-gradient(700px 380px at -12% 10%,rgba(255,46,63,.11),transparent 60%),#000 !important;color:var(--ink) !important;}
header[data-testid="stHeader"]{background:transparent !important;}
#MainMenu,footer,[data-testid="stDecoration"]{visibility:hidden;}
.block-container{padding:1.1rem 14px 4rem !important;max-width:780px !important;}
h1,h2,h3,h4{font-family:'Bricolage Grotesque',sans-serif !important;color:#fff !important;font-weight:800 !important;letter-spacing:-.035em !important;line-height:1.05 !important;}
h3{font-size:1.75rem !important;margin-top:.4rem !important;}
p,li,label{color:var(--soft) !important;font-family:'Manrope',sans-serif !important;}
a{color:var(--blue) !important;}
hr{border-color:var(--line) !important;margin:1.4rem 0 !important;}
iframe{border:0 !important;border-radius:26px;}
[data-testid="stCaptionContainer"],.stCaption{color:var(--mute) !important;}
/* ---------- buttons ---------- */
.stButton{width:100%;}
.stButton>button{background:#0b0b0e !important;color:#fff !important;border:1px solid var(--line) !important;border-radius:999px !important;min-height:48px !important;font-weight:700 !important;font-size:14px !important;padding:0 20px !important;width:100% !important;box-shadow:none !important;transition:transform .15s,border-color .2s,background .2s !important;}
.stButton>button p,.stButton>button span{color:inherit !important;font-weight:700 !important;margin:0 !important;}
.stButton>button:hover{border-color:#fff !important;background:#16161b !important;color:#fff !important;}
.stButton>button:active{transform:scale(.97);}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{background:var(--red) !important;border-color:var(--red) !important;color:#fff !important;box-shadow:0 10px 28px rgba(255,46,63,.38) !important;}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{background:#ff5563 !important;border-color:#ff5563 !important;}
/* ---------- segmented pill control (seg_box) ---------- */
div[data-testid="stHorizontalBlock"]{display:flex !important;flex-wrap:nowrap !important;gap:4px !important;width:100% !important;background:#08080a !important;border:1px solid var(--line) !important;border-radius:999px !important;padding:5px !important;margin:6px 0 16px !important;}
div[data-testid="stColumn"],div[data-testid="column"]{flex:1 1 0% !important;min-width:0 !important;max-width:none !important;width:auto !important;padding:0 !important;}
div[data-testid="stHorizontalBlock"] .stButton>button{border:0 !important;background:transparent !important;color:var(--soft) !important;min-height:42px !important;font-size:12.5px !important;padding:0 4px !important;white-space:nowrap !important;box-shadow:none !important;}
div[data-testid="stHorizontalBlock"] .stButton>button:hover{background:#17171c !important;}
div[data-testid="stHorizontalBlock"] .stButton>button[kind="primary"],div[data-testid="stHorizontalBlock"] .stButton>button[data-testid="stBaseButton-primary"]{background:#f6f6f7 !important;color:#000 !important;box-shadow:0 6px 22px rgba(255,255,255,.16) !important;}
/* ---------- inputs ---------- */
div[data-baseweb="input"],div[data-baseweb="base-input"],div[data-baseweb="textarea"]{background:#08080a !important;border:1px solid var(--line) !important;border-radius:16px !important;}
div[data-baseweb="input"]:focus-within,div[data-baseweb="textarea"]:focus-within{border-color:var(--blue) !important;box-shadow:0 0 0 3px rgba(61,116,255,.28) !important;}
.stTextInput input,.stTextArea textarea{background:transparent !important;color:#fff !important;border:0 !important;font-size:15px !important;padding:13px 16px !important;}
.stTextInput input::placeholder{color:#5d5d68 !important;}
div[data-baseweb="select"]>div{background:#08080a !important;border:1px solid var(--line) !important;border-radius:16px !important;min-height:50px !important;color:#fff !important;}
div[data-baseweb="select"] *{color:#fff !important;}
div[data-baseweb="popover"]>div{background:#0b0b0e !important;border:1px solid var(--line) !important;border-radius:16px !important;}
div[data-baseweb="popover"] li{background:transparent !important;}
div[data-baseweb="popover"] li:hover{background:#1a1a20 !important;}
[data-testid="stWidgetLabel"] p{color:#fff !important;font-weight:700 !important;font-size:13.5px !important;}
[data-baseweb="slider"] [role="slider"]{background:var(--red) !important;box-shadow:0 0 0 5px rgba(255,46,63,.25) !important;}
[data-testid="stCheckbox"] label span{color:#fff !important;}
[data-testid="stAlert"]{background:#08080a !important;border:1px solid var(--line) !important;border-radius:16px !important;}
[data-testid="stAlert"] *{color:#e8e8ee !important;}
[data-testid="stFileUploaderDropzone"]{background:#08080a !important;border:1.5px dashed var(--blue) !important;border-radius:22px !important;}
[data-testid="stAudioInput"]{background:#08080a !important;border:1px solid var(--line) !important;border-radius:999px !important;}
.stProgress>div>div{background:#17171c !important;height:8px !important;border-radius:99px !important;}
.stProgress>div>div>div{background:linear-gradient(90deg,var(--red),var(--blue)) !important;border-radius:99px !important;}
[data-testid="stSidebar"]{background:#000 !important;border-right:1px solid var(--line) !important;}
[data-testid="stSidebar"] h2{font-size:1.1rem !important;margin-top:.4rem !important;}
[data-testid="stSidebar"] .stButton>button{min-height:42px !important;font-size:13px !important;}
/* ---------- type helpers ---------- */
.kicker{font:500 11px/1 'JetBrains Mono',monospace;letter-spacing:.14em;text-transform:uppercase;color:var(--red);margin-bottom:10px;}
.kicker.b{color:var(--blue);}
.section-title{font:800 clamp(28px,8vw,40px)/1 'Bricolage Grotesque',sans-serif;letter-spacing:-.04em;color:#fff;margin:26px 0 8px;}
.section-sub{font-size:14.5px;color:var(--mute);line-height:1.55;margin-bottom:14px;}
.label{font:800 13px 'Bricolage Grotesque',sans-serif;color:#fff;letter-spacing:-.01em;margin:14px 0 2px;}
/* ---------- cards ---------- */
.card,.tool,.focus,.challenge{position:relative;background:var(--card);border:1px solid var(--line);border-radius:24px;padding:22px 20px 18px;margin:0 0 14px;--ac:#fff;}
.t-r{--ac:var(--red);} .t-b{--ac:var(--blue);}
.card:before,.tool:before,.focus:before,.challenge:before{content:"";position:absolute;left:20px;top:-1px;width:36px;height:3px;border-radius:0 0 4px 4px;background:var(--ac);box-shadow:0 0 14px var(--ac);}
.card b,.tool b{display:block;font:800 18px/1.15 'Bricolage Grotesque',sans-serif;letter-spacing:-.025em;color:#fff;margin-bottom:5px;}
.card span,.tool span{display:block;color:var(--mute) !important;font-size:13.5px;line-height:1.55;}
.tool{border-radius:18px;padding:16px 18px 13px;margin-bottom:8px;}
.tool b{font-size:16px;}
.focus h2{font-size:clamp(24px,7vw,32px) !important;margin:2px 0 12px !important;}
.focus p{margin:0;font-style:italic;color:var(--mute) !important;font-size:14px;}
.chip{display:inline-block;margin-top:10px;font:500 11px 'JetBrains Mono',monospace;letter-spacing:.08em;color:#fff;border:1px solid var(--ac);border-radius:999px;padding:5px 11px;}
.tip-box{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 6px;}
.tip-box span{font:500 11px 'JetBrains Mono',monospace;letter-spacing:.06em;color:var(--mute) !important;border:1px solid var(--line);border-radius:999px;padding:6px 12px;}
.tip-box b{color:#fff;}
/* ---------- chat ---------- */
.chat-user{max-width:86%;margin:12px 0 6px auto;padding:12px 16px;border-radius:22px 22px 6px 22px;background:#f6f6f7;color:#000 !important;font-size:14.5px;line-height:1.6;}
.chat-user .chat-label{color:#666 !important;}
.chat-ai,.latest-box{max-width:96%;margin:6px auto 16px 0;padding:14px 18px;border-radius:22px 22px 22px 6px;background:var(--card);border:1px solid var(--line);color:var(--soft);font-size:14.5px;line-height:1.7;}
.latest-box{border:1.5px solid transparent;background:linear-gradient(#08080a,#08080a) padding-box,linear-gradient(135deg,var(--red),var(--blue)) border-box;box-shadow:0 14px 50px rgba(61,116,255,.14);}
.chat-label{font:500 10px/1 'JetBrains Mono',monospace;letter-spacing:.16em;color:var(--blue);margin-bottom:8px;text-transform:uppercase;}
.latest-box .chat-label{color:var(--red);}
.chat-ai b.h,.latest-box b.h{display:block;color:#fff;margin-top:8px;font-family:'Bricolage Grotesque',sans-serif;font-size:16px;}
.chat-ai pre,.latest-box pre{background:#000;border:1px solid var(--line);border-radius:12px;padding:12px;overflow-x:auto;font-size:12.5px;color:#cfe0ff;white-space:pre-wrap;}
.chat-ai code,.latest-box code{background:#16161b;border-radius:6px;padding:1px 6px;font-size:13px;color:#ff9aa3;}
/* ---------- ticker ---------- */
.mq{overflow:hidden;margin:12px -14px 0;padding:5px 0;-webkit-mask-image:linear-gradient(90deg,transparent,#000 12%,#000 88%,transparent);mask-image:linear-gradient(90deg,transparent,#000 12%,#000 88%,transparent);}
.mq-track{display:flex;gap:10px;width:max-content;animation:mq 34s linear infinite;}
.mq.rev .mq-track{animation-direction:reverse;animation-duration:42s;}
.mq-track span{font-family:'Caveat Brush',cursive;font-size:25px;line-height:1.3;color:#f1f1ee !important;padding:0 18px;border:1.5px solid #34343b;border-radius:999px;white-space:nowrap;}
.mq-track span:nth-child(3n){border-color:var(--red);color:#ff8791 !important;}
.mq-track span:nth-child(3n+1){border-color:var(--blue);color:#97b6ff !important;}
@keyframes mq{to{transform:translateX(-50%);}}
/* ---------- newton's cradle loader ---------- */
.think{display:flex;align-items:center;gap:18px;padding:16px 20px;border:1px solid var(--line);border-radius:22px;background:var(--card);margin:10px 0;}
.think b{display:block;font:800 17px 'Bricolage Grotesque',sans-serif;letter-spacing:-.02em;color:#fff;}
.think small{display:block;color:var(--mute);font-size:12.5px;margin-top:2px;}
.dots:after{content:"";animation:dots 1.4s steps(1) infinite;}
@keyframes dots{0%{content:"";}25%{content:".";}50%{content:"..";}75%{content:"...";}}
.cradle{display:flex;height:56px;flex:none;position:relative;padding:0 3px;}
.cradle:before{content:"";position:absolute;left:0;right:0;top:0;height:3px;border-radius:3px;background:#e9e9ee;}
.cradle i{display:block;width:16px;height:52px;position:relative;transform-origin:50% 3px;}
.cradle i:before{content:"";position:absolute;left:50%;top:3px;width:1px;height:30px;background:#7a7a84;}
.cradle i:after{content:"";position:absolute;left:0;top:32px;width:16px;height:16px;border-radius:50%;background:radial-gradient(circle at 35% 30%,#fff,#a9a9b3 60%,#4a4a52);}
.cradle i:first-child:after{background:radial-gradient(circle at 35% 30%,#ffc0c6,var(--red) 55%,#6b0010);}
.cradle i:last-child:after{background:radial-gradient(circle at 35% 30%,#c4d6ff,var(--blue) 55%,#0a2470);}
.cradle i:first-child{animation:cl 1.6s infinite;}
.cradle i:last-child{animation:cr 1.6s infinite;}
@keyframes cl{0%{transform:rotate(38deg);animation-timing-function:ease-in;}25%{transform:rotate(0);}75%{transform:rotate(0);animation-timing-function:ease-out;}100%{transform:rotate(38deg);}}
@keyframes cr{0%,25%{transform:rotate(0);animation-timing-function:ease-out;}50%{transform:rotate(-38deg);animation-timing-function:ease-in;}75%,100%{transform:rotate(0);}}
.foot{text-align:center;color:var(--mute);font-size:12.5px;line-height:1.7;padding:6px 0 0;}
.foot b{color:#fff;font-family:'Bricolage Grotesque',sans-serif;}
@media (prefers-reduced-motion:reduce){.mq-track,.cradle i{animation:none !important;}}
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)

# ============================================================
#  VISUALS (each one is a small self-contained animated scene)
# ============================================================

_FONTS = "@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,700;12..96,800&family=Manrope:wght@500;700&family=Caveat+Brush&family=JetBrains+Mono:wght@500&display=swap');"

# 1+2+3) swinging blackboard + neural network canvas + hanging name tag
HERO_HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
__FONTS__
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:transparent;font-family:'Manrope',sans-serif;overflow:hidden}
.stage{position:relative;height:100%;border-radius:26px;overflow:hidden;background:#000;border:1px solid #25252b}
canvas{position:absolute;inset:0;width:100%;height:100%}
.nail{position:absolute;top:-4px;left:50%;width:12px;height:12px;margin-left:-6px;border-radius:50%;background:#fff;box-shadow:0 0 14px rgba(255,255,255,.7);z-index:5}
.swing{position:absolute;top:0;left:0;right:0;margin:0 auto;width:min(80%,350px);transform-origin:50% 0;animation:swing 5.2s ease-in-out infinite alternate;z-index:2}
@keyframes swing{from{transform:rotate(-4.5deg)}to{transform:rotate(4.5deg)}}
.ropes{display:block;width:100%;height:60px}
.ropes line{stroke:#d9d9df;stroke-width:2.4;stroke-linecap:round}
.board{position:relative;margin-top:-3px;background:#0b0c0c;border:9px solid #efeff2;border-radius:8px;padding:12px 12px 16px;text-align:center;box-shadow:-18px 14px 60px rgba(61,116,255,.30),18px 14px 60px rgba(255,46,63,.24),inset 0 0 50px rgba(255,255,255,.06)}
.board:before{content:"";position:absolute;inset:0;background:radial-gradient(120px 70px at 25% 30%,rgba(255,255,255,.05),transparent 70%),radial-gradient(160px 80px at 75% 70%,rgba(255,255,255,.04),transparent 70%);pointer-events:none}
.title{font-family:'Caveat Brush',cursive;font-size:clamp(44px,14vw,62px);line-height:1.05;color:#f5f5f0;text-shadow:0 0 2px rgba(255,255,255,.7);clip-path:inset(0 100% 0 0);animation:write 2.2s steps(20,end) .5s both}
.ul{display:block;margin:-4px auto 0;width:78%;height:12px;overflow:visible}
.ul path{fill:none;stroke-width:3.2;stroke-linecap:round;stroke-dasharray:320;stroke-dashoffset:320;animation:draw 1s ease-out 2.7s forwards}
.ul .r{stroke:#ff2e3f}.ul .b{stroke:#3d74ff;animation-delay:3.1s}
.sub{font-family:'Caveat Brush',cursive;font-size:clamp(19px,5.6vw,23px);color:#9dbbff;margin-top:6px;clip-path:inset(0 100% 0 0);animation:write 1.6s steps(24,end) 3.3s both}
.eq{display:flex;justify-content:center;gap:12px;flex-wrap:wrap;margin-top:6px;font-family:'Caveat Brush',cursive;font-size:clamp(16px,4.6vw,19px)}
.eq span{opacity:0;animation:fade .8s ease 4.6s both}.eq span+span{animation-delay:5.2s}
.eq .r{color:#ff8791}.eq .w{color:#e9e9e2}
.tray{position:absolute;left:8%;right:8%;bottom:-17px;height:10px;background:#efeff2;border-radius:0 0 6px 6px}
.tray i{position:absolute;top:-5px;height:7px;border-radius:3px}
.tray .c1{left:16%;width:20px;background:#ff2e3f}.tray .c2{left:34%;width:16px;background:#3d74ff}.tray .c3{right:18%;width:22px;background:#fff}
.hang{position:relative;margin-top:16px;display:flex;flex-direction:column;align-items:center;transform-origin:50% 0;animation:swing2 3.3s ease-in-out -1.2s infinite alternate}
@keyframes swing2{from{transform:rotate(-10deg)}to{transform:rotate(10deg)}}
.hang svg{display:block;width:60px;height:24px}.hang line{stroke:#bdbdc6;stroke-width:1.6}
.tag{background:#f6f6f7;color:#000;border-radius:14px;padding:9px 18px 10px;text-align:center;min-width:150px;max-width:260px;box-shadow:0 12px 30px rgba(0,0,0,.6),0 0 0 3px #000,0 0 0 4px #3d74ff}
.tag b{display:block;font:800 19px 'Bricolage Grotesque',sans-serif;letter-spacing:-.03em}
.tag span{display:block;font:500 10.5px 'JetBrains Mono',monospace;color:#555;margin-top:3px;line-height:1.4}
@keyframes write{from{clip-path:inset(0 100% 0 0)}to{clip-path:inset(0 0 0 0)}}
@keyframes draw{to{stroke-dashoffset:0}}
@keyframes fade{to{opacity:1}}
@media (prefers-reduced-motion:reduce){*{animation:none!important}.title,.sub{clip-path:none!important}.eq span{opacity:1!important}.ul path{stroke-dashoffset:0!important}}
</style></head><body><div class="stage"><canvas id="net"></canvas><div class="nail"></div>
<div class="swing">
<svg class="ropes" viewBox="0 0 300 60" preserveAspectRatio="none"><line x1="150" y1="0" x2="26" y2="60"/><line x1="150" y1="0" x2="274" y2="60"/></svg>
<div class="board"><div class="title">NeuroDocs</div>
<svg class="ul" viewBox="0 0 200 12" preserveAspectRatio="none"><path class="r" d="M4 7 C 40 1, 70 12, 110 6 S 170 3, 196 7"/><path class="b" d="M20 10 C 60 6, 100 12, 140 8 S 180 9, 192 10" style="stroke-width:2.2"/></svg>
<div class="sub">__SUB__</div>
<div class="eq"><span class="r">RAG = search + LLM</span><span class="w">ask &rarr; learn &rarr; test</span></div>
<div class="tray"><i class="c1"></i><i class="c2"></i><i class="c3"></i></div></div>
<div class="hang"><svg viewBox="0 0 60 24"><line x1="30" y1="0" x2="12" y2="24"/><line x1="30" y1="0" x2="48" y2="24"/></svg><div class="tag"><b>__T1__</b><span>__T2__</span></div></div>
</div></div>
<script>
(function(){
const c=document.getElementById('net'),x=c.getContext('2d');
let W,H,dpr=Math.min(window.devicePixelRatio||1,2),nodes=[],pulses=[];
const reduce=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
function size(){W=c.clientWidth;H=c.clientHeight;c.width=W*dpr;c.height=H*dpr;x.setTransform(dpr,0,0,dpr,0,0);
 const n=Math.round(W*H/6500);nodes=[];
 for(let i=0;i<n;i++)nodes.push({x:Math.random()*W,y:Math.random()*H,vx:(Math.random()-.5)*.28,vy:(Math.random()-.5)*.28,r:1+Math.random()*1.7,c:Math.random()<.5?'255,46,63':'61,116,255'});}
function frame(){
 x.clearRect(0,0,W,H);
 for(const a of nodes){if(!reduce){a.x+=a.vx;a.y+=a.vy;}if(a.x<0||a.x>W)a.vx*=-1;if(a.y<0||a.y>H)a.vy*=-1;}
 for(let i=0;i<nodes.length;i++){const a=nodes[i];
  for(let j=i+1;j<nodes.length;j++){const b=nodes[j],d=Math.hypot(a.x-b.x,a.y-b.y);
   if(d<95){x.strokeStyle='rgba(255,255,255,'+(0.16*(1-d/95))+')';x.lineWidth=.7;x.beginPath();x.moveTo(a.x,a.y);x.lineTo(b.x,b.y);x.stroke();
    if(!reduce&&Math.random()<.0016&&pulses.length<16)pulses.push({a:a,b:b,t:0,c:a.c});}}}
 for(const a of nodes){x.fillStyle='rgba('+a.c+',.95)';x.beginPath();x.arc(a.x,a.y,a.r,0,7);x.fill();}
 pulses=pulses.filter(function(p){return p.t<1});
 for(const p of pulses){p.t+=.022;const px=p.a.x+(p.b.x-p.a.x)*p.t,py=p.a.y+(p.b.y-p.a.y)*p.t;
  const g=x.createRadialGradient(px,py,0,px,py,10);g.addColorStop(0,'rgba('+p.c+',1)');g.addColorStop(1,'rgba('+p.c+',0)');
  x.fillStyle=g;x.beginPath();x.arc(px,py,10,0,7);x.fill();}
 if(!reduce)requestAnimationFrame(frame);
}
size();frame();
window.addEventListener('resize',function(){size();if(reduce)frame();});
})();
</script></body></html>"""

# 4) XP ring + animated counters
XP_HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
__FONTS__
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:transparent;font-family:'Manrope',sans-serif}
.p{height:100%;display:flex;align-items:center;gap:16px;padding:0 18px;border:1px solid #25252b;border-radius:26px;background:#08080a}
.ring{position:relative;width:118px;height:118px;flex:none}
.ring svg{width:100%;height:100%;transform:rotate(-90deg)}
.ring .tr{fill:none;stroke:#1b1b21;stroke-width:9}
.ring .pr{fill:none;stroke:url(#g);stroke-width:9;stroke-linecap:round;stroke-dasharray:327;stroke-dashoffset:327;animation:fill 1.6s cubic-bezier(.2,.7,.2,1) .2s forwards}
@keyframes fill{to{stroke-dashoffset:__OFF__}}
.mid{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center}
.mid b{font:800 30px/1 'Bricolage Grotesque',sans-serif;letter-spacing:-.04em;color:#fff}
.mid span{font:500 10px 'JetBrains Mono',monospace;letter-spacing:.14em;color:#8e8e99;margin-top:4px}
.g{flex:1;display:grid;grid-template-columns:1fr 1fr;gap:8px}
.t{border:1px solid #25252b;border-radius:16px;padding:10px 12px;background:#000}
.t b{display:block;font:800 22px/1 'Bricolage Grotesque',sans-serif;letter-spacing:-.04em;color:#fff}
.t span{display:block;font-size:11.5px;color:#8e8e99;margin-top:4px}
.t.r{border-color:rgba(255,46,63,.55)}.t.bl{border-color:rgba(61,116,255,.6)}
.pct{position:absolute;left:0;right:0;bottom:-2px;text-align:center}
</style></head><body><div class="p">
<div class="ring"><svg viewBox="0 0 120 120"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#ff2e3f"/><stop offset="1" stop-color="#3d74ff"/></linearGradient></defs><circle class="tr" cx="60" cy="60" r="52"/><circle class="pr" cx="60" cy="60" r="52"/></svg>
<div class="mid"><b data-n="__XP__">0</b><span>XP / 100</span></div></div>
<div class="g"><div class="t r"><b data-n="__Q__">0</b><span>Questions</span></div><div class="t bl"><b data-n="__QZ__">0</b><span>Quizzes</span></div><div class="t"><b data-n="__ST__">0</b><span>Day streak</span></div><div class="t"><b style="font-size:17px;padding-top:4px">__LEVEL__</b><span>Level</span></div></div>
</div>
<script>
document.querySelectorAll('[data-n]').forEach(function(e){var n=+e.dataset.n,t0=null;
 var reduce=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
 if(reduce){e.textContent=n;return}
 function s(ts){if(!t0)t0=ts;var k=Math.min((ts-t0)/1100,1);e.textContent=Math.round(n*(1-Math.pow(1-k,3)));if(k<1)requestAnimationFrame(s)}
 requestAnimationFrame(s)});
</script></body></html>"""

# 5) page banners: spinning gears / scanning document / film strip / voice bars
BANNER_HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
__FONTS__
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:transparent;font-family:'Manrope',sans-serif}
.w{position:relative;height:100%;display:flex;align-items:center;justify-content:space-between;gap:8px;padding:0 20px;border:1px solid #25252b;border-radius:26px;background:#050505;overflow:hidden}
.w:before{content:"";position:absolute;right:-70px;top:-80px;width:240px;height:240px;background:radial-gradient(circle,rgba(61,116,255,.30),transparent 65%)}
.w:after{content:"";position:absolute;left:-80px;bottom:-110px;width:220px;height:220px;background:radial-gradient(circle,rgba(255,46,63,.20),transparent 65%)}
.tx{position:relative;z-index:1}
.k{font:500 11px/1 'JetBrains Mono',monospace;letter-spacing:.14em;text-transform:uppercase;color:#ff2e3f}
h1{margin:9px 0 7px;font:800 clamp(28px,9vw,38px)/1 'Bricolage Grotesque',sans-serif;letter-spacing:-.04em;color:#fff}
p{margin:0;color:#8e8e99;font-size:13px;line-height:1.45;max-width:200px}
svg{position:relative;z-index:1;flex:none;width:132px;height:116px;overflow:visible}
.sp{animation:spin linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.ln{fill:#fff;opacity:.22;animation:lit 3.2s ease-in-out infinite}
@keyframes lit{0%,100%{opacity:.22;fill:#fff}40%{opacity:1;fill:#3d74ff}}
.laser{animation:scan 3.2s ease-in-out infinite alternate;filter:drop-shadow(0 0 5px #ff2e3f)}
@keyframes scan{from{transform:translateY(0)}to{transform:translateY(80px)}}
.nd{animation:pul 1.8s ease-in-out infinite;transform-box:fill-box;transform-origin:center}
@keyframes pul{0%,100%{transform:scale(1);opacity:.7}50%{transform:scale(1.6);opacity:1}}
.film{animation:film 1.6s linear infinite}
@keyframes film{to{transform:translateX(-36px)}}
.ring{animation:ring 2s ease-out infinite;transform-box:fill-box;transform-origin:center}
@keyframes ring{from{transform:scale(1);opacity:.8}to{transform:scale(1.9);opacity:0}}
.bar{transform-box:fill-box;transform-origin:center;animation:bar 1.1s ease-in-out infinite alternate}
@keyframes bar{from{transform:scaleY(.18)}to{transform:scaleY(1)}}
@media (prefers-reduced-motion:reduce){*{animation:none!important}}
</style></head><body><div class="w"><div class="tx"><div class="k">__KICKER__</div><h1>__TITLE__</h1><p>__SUB__</p></div><svg id="v" viewBox="0 0 132 116"></svg></div>
<script>
var kind="__KIND__",NS="http://www.w3.org/2000/svg",v=document.getElementById('v');
function el(t,a,p){var e=document.createElementNS(NS,t);for(var k in a)e.setAttribute(k,a[k]);(p||v).appendChild(e);return e}
function gear(cx,cy,r,n,col,dur,rev){
 var g=el('g',{});var w=el('g',{class:'sp'},g);w.style.transformOrigin=cx+'px '+cy+'px';w.style.animationDuration=dur+'s';if(rev)w.style.animationDirection='reverse';
 var ri=r-7,st=2*Math.PI/n,d='';
 for(var i=0;i<n;i++){var a=i*st;var pts=[[ri,a],[r,a+.18*st],[r,a+.5*st],[ri,a+.68*st]];
  for(var j=0;j<4;j++){var px=cx+pts[j][0]*Math.cos(pts[j][1]),py=cy+pts[j][0]*Math.sin(pts[j][1]);d+=(i==0&&j==0?'M':'L')+px.toFixed(1)+' '+py.toFixed(1)+' ';}}
 el('path',{d:d+'Z',fill:'none',stroke:col,'stroke-width':2.4,'stroke-linejoin':'round'},w);
 el('circle',{cx:cx,cy:cy,r:ri*.38,fill:'none',stroke:col,'stroke-width':2},w);
 el('line',{x1:cx-ri*.7,y1:cy,x2:cx+ri*.7,y2:cy,stroke:col,'stroke-width':1.4,opacity:.6},w);
}
if(kind=='gears'){gear(46,70,38,10,'#ff2e3f',9,false);gear(103,40,26,7,'#3d74ff',6.3,true);gear(97,95,19,6,'#ffffff',4.7,true);}
if(kind=='scan'){
 el('rect',{x:16,y:4,width:86,height:108,rx:9,fill:'#0a0a0c',stroke:'#fff','stroke-opacity':.45,'stroke-width':1.6});
 var ws=[60,44,64,38,56,48,62];
 for(var i=0;i<ws.length;i++){var r=el('rect',{x:28,y:18+i*13,width:ws[i],height:5,rx:2.5,class:'ln'});r.style.animationDelay=(i*.4)+'s';}
 var l=el('g',{class:'laser'});el('rect',{x:8,y:14,width:102,height:3,rx:1.5,fill:'#ff2e3f'},l);
 var pts=[[122,24],[126,58],[120,92]];
 for(var i=0;i<pts.length;i++){el('line',{x1:102,y1:30+i*30,x2:pts[i][0],y2:pts[i][1],stroke:'#3d74ff','stroke-opacity':.6,'stroke-width':1.2});
  var c=el('circle',{cx:pts[i][0],cy:pts[i][1],r:4,fill:i==1?'#ff2e3f':'#3d74ff',class:'nd'});c.style.animationDelay=(i*.5)+'s';}
}
if(kind=='film'){
 var g=el('g',{transform:'rotate(-10 66 58)'});
 el('rect',{x:-30,y:30,width:200,height:56,fill:'#0a0a0c',stroke:'#fff','stroke-opacity':.4,'stroke-width':1.4},g);
 var m=el('g',{class:'film'},g);
 for(var i=0;i<10;i++){var x0=-30+i*36;
  el('rect',{x:x0+6,y:42,width:24,height:32,rx:3,fill:i%3==0?'#ff2e3f':(i%3==1?'#3d74ff':'#ffffff'),opacity:.22},m);
  el('rect',{x:x0+10,y:33,width:8,height:5,rx:1.5,fill:'#fff',opacity:.8},m);
  el('rect',{x:x0+10,y:78,width:8,height:5,rx:1.5,fill:'#fff',opacity:.8},m);}
 el('circle',{cx:66,cy:58,r:21,fill:'none',stroke:'#ff2e3f','stroke-width':2,class:'ring'});
 el('circle',{cx:66,cy:58,r:22,fill:'#ff2e3f'});
 el('path',{d:'M59 47 L78 58 L59 69 Z',fill:'#fff'});
}
if(kind=='voice'){
 var cols=['#ff2e3f','#ffffff','#3d74ff'];
 for(var i=0;i<12;i++){var h=[50,84,64,100,72,92,58,96,68,80,52,70][i];
  var b=el('rect',{x:6+i*10.5,y:58-h/2,width:6,height:h,rx:3,fill:cols[i%3],class:'bar'});b.style.animationDelay=(i*.09)+'s';b.style.animationDuration=(0.8+(i%4)*.18)+'s';}
}
</script></body></html>"""

LOGO = "<svg width='30' height='30' viewBox='0 0 30 30' style='vertical-align:-7px'><circle cx='8' cy='9' r='3.2' fill='#ff2e3f'/><circle cx='22' cy='7' r='3.2' fill='#3d74ff'/><circle cx='15' cy='22' r='3.2' fill='#fff'/><path d='M8 9L22 7L15 22Z' fill='none' stroke='#fff' stroke-opacity='.55' stroke-width='1.2'/></svg>"

def show_html(tpl, height, **kw):
    out = tpl.replace("__FONTS__", _FONTS)
    for k, v in kw.items():
        out = out.replace("__" + k + "__", str(v))
    components.html(out, height=height)

def hero(t1, t2, sub):
    show_html(HERO_HTML, 400, T1=_html.escape(t1), T2=_html.escape(t2), SUB=_html.escape(sub))

def banner(kind, kicker, title, sub):
    show_html(BANNER_HTML, 150, KIND=kind, KICKER=_html.escape(kicker), TITLE=_html.escape(title), SUB=_html.escape(sub))

def ticker():
    topics = ["Python", "Gen AI", "RAG", "LLM", "PDF Chat", "Mock Test", "Flashcards", "Study Plan", "Voice Answers", "YouTube Summary", "Interview Prep"]
    chips = "".join("<span>" + t + "</span>" for t in topics)
    chips2 = "".join("<span>" + t + "</span>" for t in reversed(topics))
    st.markdown("<div class='mq'><div class='mq-track'>" + chips + chips + "</div></div><div class='mq rev'><div class='mq-track'>" + chips2 + chips2 + "</div></div>", unsafe_allow_html=True)

# 6) Newton's cradle loader (replaces the plain spinner)
@contextmanager
def thinking(label="Thinking", hint="Working on it"):
    slot = st.empty()
    slot.markdown("<div class='think'><div class='cradle'><i></i><i></i><i></i><i></i><i></i></div><div><b>" + label + "<span class='dots'></span></b><small>" + hint + "</small></div></div>", unsafe_allow_html=True)
    try:
        yield
    finally:
        slot.empty()

def card(title, body, tone="w", cls="card"):
    return "<div class='" + cls + " t-" + tone + "'><b>" + title + "</b><span>" + body + "</span></div>"

def section(title, sub=""):
    st.markdown("<div class='section-title'>" + title + "</div>" + ("<div class='section-sub'>" + sub + "</div>" if sub else ""), unsafe_allow_html=True)

def fmt(text):
    t = _html.escape(str(text))
    t = re.sub(r"```(?:\w+)?\n?(.*?)```", lambda m: "<pre>" + m.group(1).replace("\n", "&#10;") + "</pre>", t, flags=re.S)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?m)^#{1,6}\s*(.+)$", r"<b class='h'>\1</b>", t)
    t = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", t)
    parts = re.split(r"(<pre>.*?</pre>)", t, flags=re.S)
    return "".join(p if p.startswith("<pre>") else p.replace("\n", "<br>") for p in parts)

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
    st.session_state.quick_pick = "Learn"
if "chat_act" not in st.session_state:
    st.session_state.chat_act = "Send"
if "brain_sel" not in st.session_state:
    st.session_state.brain_sel = "LLM"
if "nav_sel" not in st.session_state:
    st.session_state.nav_sel = "Chat"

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
    st.session_state.brain_sel = "LLM"
    st.session_state.nav_sel = "Chat"
    st.rerun()

def switch_to_llm():
    st.session_state.bot_mode = "LLM Bot"
    st.session_state.current_page = "Chat"
    st.session_state.brain_sel = "LLM"
    st.session_state.nav_sel = "Chat"
    st.rerun()

def switch_to_rag():
    st.session_state.bot_mode = "RAG Bot (PDF)"
    st.session_state.current_page = "PDF Chat"
    st.session_state.brain_sel = "RAG"
    st.session_state.nav_sel = "PDF"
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
    st.caption("Your message on the right, the AI answer on the left.")
    if not st.session_state.chat:
        st.markdown(card("No chat yet", "Ask a question above.<br>Try: Teach me Gen AI, or Teach me Python.", "b"), unsafe_allow_html=True)
        return
    chat = st.session_state.chat
    for i in range(len(chat)-1, -1, -2):
        ai_msg = chat[i] if chat[i]["role"] == "assistant" else None
        user_msg = chat[i-1] if i-1 >= 0 and chat[i-1]["role"] == "user" else None
        if ai_msg is None and chat[i]["role"] == "user":
            st.markdown(f"<div class='chat-user'><div class='chat-label'>You</div>{fmt(chat[i]['content'])}</div>", unsafe_allow_html=True)
            st.markdown("<div class='chat-ai'><div class='chat-label'>NeuroDocs AI</div>Thinking...</div>", unsafe_allow_html=True)
            continue
        if user_msg:
            st.markdown(f"<div class='chat-user'><div class='chat-label'>You</div>{fmt(user_msg['content'])}</div>", unsafe_allow_html=True)
        if ai_msg:
            if i == len(chat)-1:
                st.markdown(f"<div class='latest-box'><div class='chat-label'>NeuroDocs AI - latest</div>{fmt(ai_msg['content'])}</div>", unsafe_allow_html=True)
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
                st.markdown(f"<div class='chat-ai'><div class='chat-label'>NeuroDocs AI</div>{fmt(ai_msg['content'])}</div>", unsafe_allow_html=True)

if st.session_state.pending_q and st.session_state.user:
    q_to_ask = st.session_state.pending_q
    st.session_state.pending_q = ""
    if q_to_ask not in st.session_state.search_history:
        st.session_state.search_history.insert(0, q_to_ask)
    st.session_state.chat.append({"role": "user", "content": q_to_ask})
    with thinking("Thinking", "Reading your question"):
        ans = ask_ai(q_to_ask)
    st.session_state.chat.append({"role": "assistant", "content": ans})
    st.session_state.last_answer = ans
    st.session_state.analytics["questions"] += 1
    st.session_state.analytics["xp"] += 5
    st.session_state.current_page = "Chat"
    st.rerun()

# ============================================================
#  LOGIN
# ============================================================
if not st.session_state.user:
    hero("Hi, guest", "Log in below to start", "learn anything, from anywhere")
    ticker()
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    if st.button("One Click Login - Direct Entry", key="direct_login_btn_main", use_container_width=True, type="primary"):
        st.session_state.user = "Viraj"
        st.session_state.goal = "Top in Exam"
        st.success("Welcome Viraj!")
        time.sleep(0.5)
        st.rerun()
    st.markdown("<p style='text-align:center;color:#5d5d68 !important;margin:14px 0'>or</p>", unsafe_allow_html=True)
    st.markdown(card("Welcome back", "Log in to start your study journey.<br>New here? The same form creates your account in 10 seconds.", "b"), unsafe_allow_html=True)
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
    st.markdown(card("What you get", "Unlimited questions - YouTube summary - PDF chat with RAG<br>Mock test with timer - Study plan - Flashcards<br>Saved chats - Daily goal and XP points", "r"), unsafe_allow_html=True)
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

hero("Hi, " + str(st.session_state.user), "Level: " + level + "  |  Goal: " + str(st.session_state.goal), "learn anything, from anywhere")
ticker()

focus_list = ["Gen AI Roadmap - Day 1: Python Basics", "Python - Variables and Loops", "LLM - What is LLM?", "RAG - How PDF Chat Works", "Interview Prep - Top 5 Questions"]
focus_today = focus_list[st.session_state.analytics["questions"] % len(focus_list)]
quotes = ["Small steps every day make a big future.", "Consistency beats motivation.", "Learn today, lead tomorrow.", "Your future is built today."]
quote_today = quotes[st.session_state.analytics["questions"] % len(quotes)]
st.markdown(f"<div style='height:16px'></div><div class='focus t-r'><div class='kicker'>Today's focus</div><h2>{focus_today}</h2><p>\"{quote_today}\"</p><span class='chip'>GOAL: {_html.escape(str(st.session_state.goal))}</span></div>", unsafe_allow_html=True)

a_real = st.session_state.analytics
show_html(XP_HTML, 150, XP=a_real["xp"], Q=a_real["questions"], QZ=a_real["quizzes"], ST=a_real["streak"], LEVEL=level, OFF=round(327 * (1 - xp_percent / 100), 1))
st.caption(f"XP Progress: {xp} / 100 - {xp_percent}% to next level")

st.session_state.quick_pick = seg_box("quick_pick", ["Learn", "Practice", "Plan"])
if st.session_state.quick_pick == "Learn":
    st.markdown(card("Learn now", "Pick a trending question below in Chat and start.<br>Easy and fast.", "b"), unsafe_allow_html=True)
if st.session_state.quick_pick == "Practice":
    st.markdown(card("Practice now", "Go to Tools - Study - Start Quiz.<br>Test yourself daily.", "r"), unsafe_allow_html=True)
if st.session_state.quick_pick == "Plan":
    st.markdown(card("Plan now", "Go to Tools - Planner - Make My Study Plan.<br>Plan your week.", "w"), unsafe_allow_html=True)

challenges = ["What is Python? Explain in 3 lines.", "What is Gen AI? Give 2 examples.", "What is RAG? Explain simply.", "What is LLM? Explain simply."]
day_chal = challenges[a_real["questions"] % len(challenges)]
st.markdown(f"<div class='challenge t-b'><div class='kicker b'>Daily challenge</div><b style='font:800 20px/1.2 Bricolage Grotesque,sans-serif;color:#fff;letter-spacing:-.025em'>{day_chal}</b><br><span class='chip'>+10 XP</span></div>", unsafe_allow_html=True)
if st.button("Take Daily Challenge", key="daily_chal_btn"):
    set_pending(day_chal + " This is my daily challenge, give answer and give me next challenge also.")

# ============================================================
#  SIDEBAR (same controls)
# ============================================================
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

st.markdown("<div class='label'>Choose your brain</div>", unsafe_allow_html=True)
brain_pick = seg_box("brain_sel", ["LLM", "RAG"])
if brain_pick == "LLM" and st.session_state.bot_mode != "LLM Bot":
    switch_to_llm()
if brain_pick == "RAG" and st.session_state.bot_mode != "RAG Bot (PDF)":
    switch_to_rag()
st.markdown("<div class='label'>Navigate</div>", unsafe_allow_html=True)
nav_pick = seg_box("nav_sel", ["Chat", "Tools", "PDF", "Videos"])
page_map = {"Chat": "Chat", "Tools": "Tools", "PDF": "PDF Chat", "Videos": "Videos"}
target_page = page_map.get(nav_pick, "Chat")
if target_page != st.session_state.current_page:
    if target_page == "PDF Chat":
        switch_to_rag()
    elif target_page == "Chat":
        switch_to_llm()
    else:
        st.session_state.current_page = target_page
        st.rerun()
st.markdown(f"<div class='tip-box'><span>You are on <b>{st.session_state.current_page}</b></span><span>Bot <b>{st.session_state.bot_mode}</b></span></div>", unsafe_allow_html=True)

# ============================================================
#  PAGE: CHAT
# ============================================================
if st.session_state.current_page == "Chat":
    banner("voice", "Chat", "Ask anything", "Type or speak. The answer lands on top.")
    section("Trending questions", "Select one, press Ask.")
    trending = [
        "Teach me Gen AI from zero to advanced - full roadmap",
        "How to become a Gen AI Engineer?",
        "Teach me Python from zero - Day 1 to Day 7 plan",
        "How to learn AI in 30 days?",
        "What is ChatGPT and LLM? Simple example",
        "Teach me JavaScript from zero",
        "How to get a job in AI?",
        "What is RAG? Simple example",
        "Teach me Machine Learning from zero",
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
    section("Chat and speak", "Your question goes up, the AI answer comes on top.")
    user_q = st.text_input("Ask anything... e.g. Teach me Gen AI", key="main_chat_input_main")
    audio = st.audio_input("Press mic and speak...", key="mic_main_input_fixed")
    if audio is not None:
        audio_bytes = audio.read()
        if audio_bytes and len(audio_bytes) > 100:
            with thinking("Listening", "Turning your voice into text"):
                voice_text = transcribe_voice(audio_bytes, GROQ_KEY)
            if voice_text:
                st.success(f"You Said: {voice_text}")
                set_pending(voice_text)
            else:
                st.warning("Voice not understood. Please speak again.")
    st.session_state.chat_act = seg_box("chat_act", ["Send", "Listen"])
    if st.session_state.chat_act == "Send":
        if st.button("Send / Ask", key="send_chat_btn_main", use_container_width=True, type="primary"):
            if user_q.strip():
                set_pending(user_q.strip())
            else:
                st.warning("Please write something or speak first!")
    if st.session_state.chat_act == "Listen":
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

# ============================================================
#  PAGE: TOOLS
# ============================================================
if st.session_state.current_page == "Tools":
    banner("gears", "Tools", "Your toolbox", "Pick a topic, then press any tool.")
    topic = st.text_input("Write Topic - e.g. Python, Gen AI, LLM", placeholder="Type Python...", key="tool_topic_input_main", value=st.session_state.tool_topic)
    st.session_state.tool_topic = topic

    section("Study tools", "Learn, test and remember.")
    st.markdown(card("Make Quiz", "5 MCQs with options and answers.<br>Test yourself.", "b", "tool"), unsafe_allow_html=True)
    if st.button("Start Quiz", key="space1_quiz"):
        set_pending(f"Make 5 MCQs on {topic.strip() if topic.strip() else 'Gen AI'}. Each with 4 options A,B,C,D and correct answer at end. Simple English.")
    st.markdown(card("Make Notes", "Exam notes with definitions and examples.<br>Easy to revise.", "b", "tool"), unsafe_allow_html=True)
    if st.button("Make Notes", key="space1_notes"):
        set_pending(f"Make exam notes on {topic.strip() if topic.strip() else 'Python'} with headings, definitions, examples, important points. Simple English.")
    st.markdown(card("Flashcards", "8 flashcards in Q and A format.<br>Easy to remember.", "b", "tool"), unsafe_allow_html=True)
    if st.button("Make Flashcards", key="space1_flash"):
        set_pending(f"Make 8 flashcards on {topic.strip() if topic.strip() else 'Python'}. Format: Q: ... A: ... Simple English.")
    st.markdown(card("Mind Map", "Full topic in tree format.<br>See the full picture.", "b", "tool"), unsafe_allow_html=True)
    if st.button("Make Mind Map", key="space1_mind"):
        set_pending(f"Make mind map for {topic.strip() if topic.strip() else 'Gen AI'} in tree format with branches. Simple English.")
    st.markdown(card("Teach Me", "Like a friendly teacher, step by step.<br>Very simple.", "b", "tool"), unsafe_allow_html=True)
    if st.button("Teach Me This Topic", key="space1_teach"):
        set_pending(f"Teach me {topic.strip() if topic.strip() else 'Gen AI'} from zero in simple English with examples, step by step. Like a friendly teacher.")
    st.markdown(card("Mock Test", "5 MCQs with timer.<br>Real exam feeling.", "b", "tool"), unsafe_allow_html=True)
    if st.button("Start Mock Test", key="space1_mock"):
        set_pending(f"Make a mock test of 5 MCQs on {topic.strip() if topic.strip() else 'Gen AI'} with timer 5 minutes. Give questions, options, and answers at end. Simple English.")

    section("Summary tools", "Short, clear and fast.")
    st.markdown(card("Make Summary", "10 simple points with headings.<br>Quick revision.", "w", "tool"), unsafe_allow_html=True)
    if st.button("Make Summary", key="space2_summary"):
        set_pending(f"Make summary of {topic.strip() if topic.strip() else 'Gen AI'} in 10 simple points with headings. Simple English.")
    st.markdown(card("Code Explainer", "Line by line code in simple English.<br>Easy to understand.", "w", "tool"), unsafe_allow_html=True)
    if st.button("Explain Code", key="space2_code"):
        set_pending(f"Explain code concept {topic.strip() if topic.strip() else 'Python function'} in simple English line by line with example.")

    section("YouTube tools", "Paste a link, get summary + quiz + notes.")
    yt_link = st.text_input("Paste YouTube Link for Summary", placeholder="https://youtube.com/watch?v=...", key="yt_link_input_main")
    st.markdown(card("YouTube Video", "Summary + Quiz + Notes in one.<br>Watch less, learn more.", "r", "tool"), unsafe_allow_html=True)
    if st.button("YouTube Summary + Quiz + Notes", key="space2_yt"):
        if not yt_link.strip():
            st.warning("Paste YouTube Link first!")
        else:
            set_pending(f"Summarize this YouTube video: {yt_link}. Give 10 points summary, 5 MCQs and short notes. Simple English.")

    section("Career tools", "Learn and get the job.")
    st.markdown(card("Interview Questions", "10 Q and A for fresher job.<br>Be ready for the interview.", "r", "tool"), unsafe_allow_html=True)
    if st.button("Interview Questions", key="space3_interview"):
        set_pending(f"Make 10 interview questions and answers on {topic.strip() if topic.strip() else 'Gen AI'} for fresher job. Simple English.")
    st.markdown(card("Project Ideas", "5 portfolio projects to get a job.<br>Show your skills.", "r", "tool"), unsafe_allow_html=True)
    if st.button("Project Ideas", key="space3_project"):
        set_pending(f"Give 5 best project ideas on {topic.strip() if topic.strip() else 'Python'} for portfolio to get job. With steps and tools. Simple English.")
    st.markdown(card("Resume Builder", "Professional resume template.<br>Get shortlisted.", "r", "tool"), unsafe_allow_html=True)
    if st.button("Resume Builder", key="space3_resume"):
        set_pending(f"Make a professional resume template for {topic.strip() if topic.strip() else 'Gen AI Engineer'} fresher. Include Summary, Skills, Projects, Education, Contact. Simple English.")
    st.markdown(card("Grammar Fixer", "Original, corrected and why.<br>Improve your English.", "r", "tool"), unsafe_allow_html=True)
    if st.button("Grammar Fixer", key="space3_grammar"):
        set_pending(f"Fix grammar and make this sentence better in simple English: {topic.strip() if topic.strip() else 'My English sentence'}. Show original, corrected, and why.")
    st.markdown(card("Essay Writer", "200 word simple essay.<br>For school and college.", "r", "tool"), unsafe_allow_html=True)
    if st.button("Essay Writer", key="space3_essay"):
        set_pending(f"Write a simple 200 word essay on {topic.strip() if topic.strip() else 'My School'} in Simple English for school student.")
    st.markdown(card("Career Counselor", "Full career plan with skills and jobs.<br>Clear roadmap.", "r", "tool"), unsafe_allow_html=True)
    if st.button("Career Counselor", key="space3_career"):
        set_pending(f"I want to build career in {topic.strip() if topic.strip() else 'Gen AI'}. Give full career plan: what to learn, what jobs, salary, skills, roadmap. Simple English.")

    section("Study planner", "Select days and hours, AI builds your plan.")
    st.session_state.planner_days = st.selectbox("How Many Days?", [3, 7, 14, 30], index=[3, 7, 14, 30].index(st.session_state.planner_days) if st.session_state.planner_days in [3, 7, 14, 30] else 1, key="planner_days_select")
    st.session_state.planner_hours = st.selectbox("Hours Per Day?", [1, 2, 3, 4], index=[1, 2, 3, 4].index(st.session_state.planner_hours) if st.session_state.planner_hours in [1, 2, 3, 4] else 1, key="planner_hours_select")
    planner_goal = st.text_input("Planner Goal - e.g. Learn Python, Exam, Gen AI Job", placeholder="Write your goal...", key="planner_goal_input")
    st.markdown(card("My Plan", "Daily tasks + revision + test.<br>Full plan in one click.", "b", "tool"), unsafe_allow_html=True)
    if st.button("Make My Study Plan", key="space4_planner_btn", type="primary", use_container_width=True):
        g = planner_goal.strip() if planner_goal.strip() else (topic.strip() if topic.strip() else "Gen AI Engineer")
        set_pending(f"Make {st.session_state.planner_days}-day study plan for {g}. I can study {st.session_state.planner_hours} hours per day. Give daily tasks, revision, test, and motivation. Simple English. Goal: {st.session_state.goal}")

if st.session_state.current_page == "PDF Chat":
    banner("scan", "PDF chat", "Read my PDF", "RAG bot is on. Answers come only from your file.")
    st.markdown(f"<div class='tip-box'><span>Current document <b>{_html.escape(str(st.session_state.doc_name))}</b></span></div>", unsafe_allow_html=True)
    st.markdown(card("Three steps", "<b style='display:inline;font-size:14px;color:#fff'>1</b> Upload PDF &nbsp; <b style='display:inline;font-size:14px;color:#fff'>2</b> Build brain &nbsp; <b style='display:inline;font-size:14px;color:#fff'>3</b> Ask below", "r"), unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload PDF", type=["pdf"], key="pdf_uploader_main_fixed")
    if uploaded is not None:
        if st.button("Build Brain From PDF", key="build_brain_btn_main", type="primary"):
            with thinking("Building brain", "Reading every page of your PDF"):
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
    section("Ask from your PDF", "Same page. Same brain.")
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
                with thinking("Searching your PDF", "Finding the best pages"):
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

# ============================================================
#  PAGE: VIDEOS
# ============================================================
if st.session_state.current_page == "Videos":
    banner("film", "Videos", "Learn on screen", "Load a video, then get a summary or a quiz in Chat.")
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
        tone = "r" if i % 2 == 0 else "b"
        st.markdown(card(video['title'], video['desc'] + "<br>Tag: " + video['tag'], tone), unsafe_allow_html=True)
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
        section("Now playing")
        st.video(st.session_state.selected_video)

st.divider()
st.markdown("<div class='foot'>Made with love by <b>Viraj &amp; Swapnil</b><br>D.R High School, Nandurbar - NeuroDocs AI 2026</div>", unsafe_allow_html=True)
