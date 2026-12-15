import streamlit as st
import streamlit.components.v1 as components
import json, time, os, requests, base64, re, sqlite3, hashlib, tempfile, math, html as _html
import pandas as pd
import altair as alt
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
try:
    SECRET_KEY = st.secrets.get("GROQ_API_KEY", "")
except Exception:
    SECRET_KEY = ""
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

def voice_code():
    return {"Hindi": "hi", "Marathi": "mr"}.get(st.session_state.get("lang"), "en")

def clean_for_voice(text):
    text = re.sub(r'[\U00010000-\U0010ffff]', '', text)
    text = re.sub(r'[^A-Za-z0-9\u0900-\u097F\s.,?!]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text[:1200]

def build_prompt(question, mode, detail, lang, extra, bot_mode, context=""):
    detail_map = {1: "Answer in 1 line", 2: "Answer in short", 3: "Answer in detail", 4: "Answer in very detail with example", 5: "Answer like a full chapter with headings"}
    lang_map = {"English": "Answer in English", "Simple English": "Answer in very simple English", "Hindi": "Answer in simple Hindi using Devanagari script", "Marathi": "Answer in simple Marathi using Devanagari script"}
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
        data = {"model": "whisper-large-v3", "language": voice_code()}
        headers = {"Authorization": f"Bearer {groq_key}"}
        r = requests.post("https://api.groq.com/openai/v1/audio/transcriptions", headers=headers, files=files, data=data, timeout=30)
        if r.status_code == 200:
            return r.json().get("text", "")
        return ""
    except Exception:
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

def speak_text_fast(text, lang_code=None):
    try:
        lang_code = lang_code or voice_code()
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

def autoplay_audio(audio_bytes):
    b64 = base64.b64encode(audio_bytes).decode()
    st.markdown("<audio autoplay='true'><source src='data:audio/mp3;base64," + b64 + "' type='audio/mp3'></audio>", unsafe_allow_html=True)

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Manrope:wght@400;500;600;700;800&family=Caveat+Brush&family=JetBrains+Mono:wght@500&display=swap');
:root{--ink:#f3f5ee;--soft:#cfd6cb;--mute:#889188;--line:#202a24;--card:#070a08;--board:#1d5238;--board2:#143d2a;--green:#35d07f;--chalk:#f3f5ee;}
html,body,[data-testid="stAppViewContainer"]{background:#000 !important;font-family:'Manrope',sans-serif !important;}
.stApp{background:radial-gradient(800px 420px at 90% -8%,rgba(var(--acc-rgb),.20),transparent 62%),radial-gradient(700px 400px at -10% 18%,rgba(53,208,127,.10),transparent 62%),#000 !important;color:var(--ink) !important;}
header[data-testid="stHeader"]{background:transparent !important;}
header[data-testid="stHeader"] button,header[data-testid="stHeader"] svg{color:#fff !important;}
#MainMenu,footer,[data-testid="stDecoration"]{visibility:hidden;}
.block-container{padding:.9rem 14px 150px !important;max-width:760px !important;}
h1,h2,h3,h4{font-family:'Bricolage Grotesque',sans-serif !important;color:#fff !important;font-weight:800 !important;letter-spacing:-.035em !important;line-height:1.05 !important;}
h3{font-size:1.6rem !important;margin-top:.4rem !important;}
p,li,label{color:var(--soft) !important;font-family:'Manrope',sans-serif !important;}
a{color:var(--green) !important;}
hr{border-color:var(--line) !important;margin:1.3rem 0 !important;}
iframe{border:0 !important;border-radius:28px;}
[data-testid="stCaptionContainer"],.stCaption{color:var(--mute) !important;}
/* ---------- buttons ---------- */
.stButton{width:100%;}
.stButton>button{background:#0b0f0d !important;color:#fff !important;border:1px solid #26352d !important;border-radius:16px !important;min-height:50px !important;font-weight:700 !important;font-size:14px !important;padding:0 20px !important;width:100% !important;box-shadow:none !important;transition:transform .15s,border-color .2s,background .2s !important;}
.stButton>button p,.stButton>button span{color:inherit !important;font-weight:700 !important;margin:0 !important;}
.stButton>button:hover{border-color:var(--green) !important;background:#10201a !important;color:#fff !important;}
.stButton>button:active{transform:scale(.97);}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{background:var(--acc) !important;border-color:var(--acc) !important;color:#fff !important;box-shadow:0 12px 32px rgba(var(--acc-rgb),.42) !important;}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.15);}
/* ---------- segmented control ---------- */
div[data-testid="stHorizontalBlock"]{display:flex !important;flex-wrap:nowrap !important;gap:4px !important;width:100% !important;background:#060908 !important;border:1px solid #1f2b25 !important;border-radius:20px !important;padding:5px !important;margin:6px 0 14px !important;}
div[data-testid="stColumn"],div[data-testid="column"]{flex:1 1 0% !important;min-width:0 !important;max-width:none !important;width:auto !important;padding:0 !important;}
div[data-testid="stHorizontalBlock"] .stButton>button{border:0 !important;background:transparent !important;color:var(--soft) !important;min-height:42px !important;border-radius:15px !important;font-size:12.5px !important;padding:0 4px !important;white-space:nowrap !important;box-shadow:none !important;}
div[data-testid="stHorizontalBlock"] .stButton>button:hover{background:#12201a !important;}
div[data-testid="stHorizontalBlock"] .stButton>button[kind="primary"],div[data-testid="stHorizontalBlock"] .stButton>button[data-testid="stBaseButton-primary"]{background:var(--acc) !important;color:#fff !important;box-shadow:0 8px 24px rgba(var(--acc-rgb),.45) !important;}
/* ---------- big LLM / RAG switch ---------- */
div[data-testid="stHorizontalBlock"]:has(.st-key-brain_sel_btn_LLM){padding:6px !important;border-radius:24px !important;border-color:rgba(var(--acc-rgb),.55) !important;box-shadow:0 0 40px rgba(var(--acc-rgb),.18);}
div[data-testid="stHorizontalBlock"]:has(.st-key-brain_sel_btn_LLM) .stButton>button{min-height:56px !important;font:800 17px 'Bricolage Grotesque',sans-serif !important;border-radius:18px !important;letter-spacing:-.02em;}
/* ---------- bottom app dock (nav) ---------- */
div[data-testid="stHorizontalBlock"]:has(.st-key-nav_sel_btn_Chat){position:fixed !important;left:50%;bottom:14px;transform:translateX(-50%);width:min(94vw,500px) !important;z-index:999;background:rgba(5,8,6,.9) !important;-webkit-backdrop-filter:blur(18px);backdrop-filter:blur(18px);border:1px solid #28382f !important;border-radius:28px !important;padding:6px !important;margin:0 !important;box-shadow:0 20px 60px rgba(0,0,0,.85),0 0 0 1px rgba(255,255,255,.03);}
div[data-testid="stHorizontalBlock"]:has(.st-key-nav_sel_btn_Chat) .stButton>button{flex-direction:column !important;gap:4px !important;min-height:60px !important;border-radius:22px !important;font-size:11.5px !important;}
div[data-testid="stHorizontalBlock"]:has(.st-key-nav_sel_btn_Chat) .stButton>button::before{content:"";display:block;width:22px;height:22px;background:currentColor;-webkit-mask-repeat:no-repeat;mask-repeat:no-repeat;-webkit-mask-position:center;mask-position:center;-webkit-mask-size:contain;mask-size:contain;}
.st-key-nav_sel_btn_Chat button::before{-webkit-mask-image:url("data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path d='M3 4h18v13H9l-6 5z'/></svg>");mask-image:url("data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path d='M3 4h18v13H9l-6 5z'/></svg>");}
.st-key-nav_sel_btn_Tools button::before{-webkit-mask-image:url("data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path d='M3 3h8v8H3zM13 3h8v8h-8zM3 13h8v8H3zM13 13h8v8h-8z'/></svg>");mask-image:url("data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path d='M3 3h8v8H3zM13 3h8v8h-8zM3 13h8v8H3zM13 13h8v8h-8z'/></svg>");}
.st-key-nav_sel_btn_PDF button::before{-webkit-mask-image:url("data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path fill-rule='evenodd' d='M5 2h9l6 6v14H5zM13 3.5V9h5.5zM8 13h8v1.6H8zM8 16.5h8v1.6H8z'/></svg>");mask-image:url("data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path fill-rule='evenodd' d='M5 2h9l6 6v14H5zM13 3.5V9h5.5zM8 13h8v1.6H8zM8 16.5h8v1.6H8z'/></svg>");}
.st-key-nav_sel_btn_Videos button::before{-webkit-mask-image:url("data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path fill-rule='evenodd' d='M2 5h20v14H2zM10 8.5v7l6-3.5z'/></svg>");mask-image:url("data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path fill-rule='evenodd' d='M2 5h20v14H2zM10 8.5v7l6-3.5z'/></svg>");}
/* ---------- text inputs ---------- */
div[data-baseweb="input"],div[data-baseweb="base-input"],div[data-baseweb="textarea"]{background:#060908 !important;border:1px solid #26352d !important;border-radius:16px !important;}
div[data-baseweb="input"]:focus-within,div[data-baseweb="textarea"]:focus-within{border-color:var(--acc) !important;box-shadow:0 0 0 3px rgba(var(--acc-rgb),.28) !important;}
.stTextInput input,.stTextArea textarea{background:transparent !important;color:#fff !important;border:0 !important;font-size:15px !important;padding:14px 16px !important;}
.stTextInput input::placeholder{color:#58645c !important;}
[data-testid="stWidgetLabel"] p{color:#fff !important;font-weight:700 !important;font-size:13.5px !important;}
/* ---------- chip radios (replace dropdowns + sliders) ---------- */
div[role="radiogroup"]{display:flex !important;flex-wrap:wrap !important;gap:8px !important;}
div[role="radiogroup"]>label{background:#060908 !important;border:1px solid #26352d !important;border-radius:14px !important;padding:9px 15px !important;margin:0 !important;cursor:pointer;transition:all .18s;}
div[role="radiogroup"]>label>div:first-of-type{display:none !important;}
div[role="radiogroup"]>label p{color:var(--soft) !important;font-size:13.5px !important;font-weight:700 !important;margin:0 !important;}
div[role="radiogroup"]>label:hover{border-color:var(--green) !important;}
div[role="radiogroup"]>label:has(input:checked){background:rgba(var(--acc-rgb),.18) !important;border-color:var(--acc) !important;box-shadow:0 0 0 1px var(--acc),0 8px 26px rgba(var(--acc-rgb),.28) !important;}
div[role="radiogroup"]>label:has(input:checked) p{color:#fff !important;}
.st-key-trending_select_main div[role="radiogroup"]{flex-direction:column !important;flex-wrap:nowrap !important;}
.st-key-trending_select_main div[role="radiogroup"]>label{width:100% !important;border-radius:18px !important;padding:14px 18px !important;}
[data-testid="stToggle"] label span{color:#fff !important;font-weight:700 !important;}
/* ---------- uploader / audio / alerts ---------- */
[data-testid="stFileUploaderDropzone"]{background:rgba(29,82,56,.25) !important;border:2px dashed var(--green) !important;border-radius:24px !important;}
[data-testid="stAudioInput"]{background:#060908 !important;border:1px solid #26352d !important;border-radius:18px !important;}
[data-testid="stAlert"]{background:#060908 !important;border:1px solid #26352d !important;border-radius:16px !important;}
[data-testid="stAlert"] *{color:#e6ece4 !important;}
/* ---------- chalkboard panels (st.container) ---------- */
div[class*="st-key-panel_"]{background:linear-gradient(160deg,rgba(29,82,56,.40),rgba(5,9,7,.96) 70%) !important;border:1px solid #2b4a3a !important;border-radius:28px !important;padding:18px 16px !important;margin-bottom:14px !important;}
/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{background:linear-gradient(rgba(255,255,255,.028) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.028) 1px,transparent 1px),radial-gradient(420px 260px at 50% -40px,rgba(53,208,127,.22),transparent 70%),#030504 !important;background-size:26px 26px,26px 26px,100% 100%,100% 100% !important;border-right:1px solid #1d2a23 !important;}
[data-testid="stSidebar"] .stButton>button{min-height:44px !important;font-size:13px !important;border-radius:14px !important;}
[data-testid="stExpander"]{background:rgba(6,10,8,.92) !important;border:1px solid #213329 !important;border-radius:20px !important;margin-bottom:10px !important;overflow:hidden;}
[data-testid="stExpander"] summary{padding:12px 16px !important;}
[data-testid="stExpander"] summary p{font-family:'Caveat Brush',cursive !important;font-size:22px !important;color:var(--chalk) !important;margin:0 !important;letter-spacing:.3px;}
[data-testid="stExpander"] summary svg{color:var(--green) !important;}
.sb-profile{position:relative;display:flex;align-items:center;gap:14px;padding:16px;margin:2px 0 12px;border-radius:24px;background:linear-gradient(150deg,#1d5238,#0f2a1d);border:5px solid #000;box-shadow:0 0 0 1px #3d3d3d,0 14px 40px rgba(0,0,0,.6);}
.sb-ring{position:relative;width:62px;height:62px;flex:none;border-radius:50%;}
.sb-ring:before{content:"";position:absolute;inset:0;border-radius:50%;background:conic-gradient(var(--acc),#35d07f,#fff,var(--acc));animation:spin 5s linear infinite;}
.sb-ring span{position:absolute;inset:4px;border-radius:50%;background:#050806;display:grid;place-items:center;font:800 26px 'Bricolage Grotesque',sans-serif;color:#fff;}
.sb-profile b{display:block;font:800 21px/1.1 'Bricolage Grotesque',sans-serif;letter-spacing:-.03em;color:#fff;}
.sb-profile small{display:block;font:500 11px 'JetBrains Mono',monospace;letter-spacing:.08em;color:#a6d8bb;margin-top:5px;}
.sb-xp{height:7px;border-radius:9px;background:#0b1a13;margin-top:9px;overflow:hidden;}
.sb-xp i{display:block;height:100%;border-radius:9px;background:linear-gradient(90deg,var(--acc),#35d07f);}
.sb-sign{width:150px;margin:0 auto 6px;transform-origin:50% 0;animation:swing 4s ease-in-out infinite alternate;text-align:center;}
.sb-sign:before{content:"";display:block;width:60px;height:22px;margin:0 auto;border:2px solid #cfd6cb;border-bottom:0;border-radius:60px 60px 0 0;clip-path:polygon(0 0,100% 0,50% 100%);}
.sb-sign span{display:block;margin-top:-2px;font-family:'Caveat Brush',cursive;font-size:21px;color:var(--chalk);padding:6px 10px;background:linear-gradient(150deg,#1d5238,#12331f);border:4px solid #000;border-radius:8px;box-shadow:0 0 0 1px #444;}
@keyframes swing{from{transform:rotate(-6deg);}to{transform:rotate(6deg);}}
@keyframes spin{to{transform:rotate(360deg);}}
.pill{display:inline-flex;align-items:center;gap:7px;font:500 11px 'JetBrains Mono',monospace;letter-spacing:.05em;color:#cfd6cb !important;border:1px solid #26352d;border-radius:999px;padding:6px 12px;margin:0 6px 8px 0;}
.pill i{width:8px;height:8px;border-radius:50%;background:#ff3347;box-shadow:0 0 10px #ff3347;}
.pill.on i{background:#35d07f;box-shadow:0 0 10px #35d07f;}
.bar{height:10px;border-radius:9px;background:#0d1a13;overflow:hidden;margin:6px 0 4px;border:1px solid #1d2d24;}
.bar i{display:block;height:100%;background:linear-gradient(90deg,var(--acc),#35d07f);border-radius:9px;}
.favchip{font-size:12.5px;color:var(--soft);background:#08100c;border:1px solid #213329;border-radius:12px;padding:8px 11px;margin-bottom:6px;line-height:1.4;}
/* ---------- app bar ---------- */
.appbar{display:flex;align-items:center;justify-content:space-between;margin:2px 0 12px;}
.brand{display:flex;align-items:center;gap:9px;font:800 22px 'Bricolage Grotesque',sans-serif;letter-spacing:-.04em;color:#fff;}
.abr{display:flex;gap:7px;}
.modepill,.xpchip{display:inline-flex;align-items:center;gap:7px;font:500 11px 'JetBrains Mono',monospace;letter-spacing:.06em;color:#fff;border:1px solid #28382f;border-radius:999px;padding:7px 12px;background:#060908;}
.modepill{border-color:rgba(var(--acc-rgb),.7);}
.modepill i{width:8px;height:8px;border-radius:50%;background:var(--acc);box-shadow:0 0 12px var(--acc);animation:beat 1.4s ease-in-out infinite;}
@keyframes beat{50%{transform:scale(1.7);opacity:.6;}}
.modeinfo{display:flex;gap:12px;align-items:center;border:1px solid rgba(var(--acc-rgb),.45);background:rgba(var(--acc-rgb),.08);border-radius:18px;padding:12px 16px;margin:0 0 12px;}
.modeinfo b{font:800 15px 'Bricolage Grotesque',sans-serif;color:#fff;letter-spacing:-.02em;white-space:nowrap;}
.modeinfo span{font-size:13px;color:var(--soft);line-height:1.45;}
/* ---------- type helpers ---------- */
.kicker{font:500 11px/1 'JetBrains Mono',monospace;letter-spacing:.14em;text-transform:uppercase;color:var(--acc);margin-bottom:10px;}
.kicker.g{color:var(--green);}
.section-title{font:800 clamp(28px,8vw,38px)/1 'Bricolage Grotesque',sans-serif;letter-spacing:-.045em;color:#fff;margin:26px 0 8px;}
.section-sub{font-size:14.5px;color:var(--mute);line-height:1.55;margin-bottom:14px;}
.label{font-family:'Caveat Brush',cursive;font-size:22px;color:var(--chalk);margin:14px 0 2px;}
/* ---------- cards ---------- */
.card,.tool,.focus,.challenge{position:relative;background:var(--card);border:1px solid var(--line);border-radius:24px;padding:22px 20px 18px;margin:0 0 14px;--ac:#f3f5ee;}
.t-r{--ac:#ff3347;} .t-b{--ac:#3d7bff;} .t-g{--ac:#35d07f;}
.card:before,.tool:before,.focus:before,.challenge:before{content:"";position:absolute;left:20px;top:-1px;width:36px;height:3px;border-radius:0 0 4px 4px;background:var(--ac);box-shadow:0 0 14px var(--ac);}
.card b,.tool b{display:block;font:800 18px/1.15 'Bricolage Grotesque',sans-serif;letter-spacing:-.025em;color:#fff;margin-bottom:5px;}
.card span,.tool span{display:block;color:var(--mute) !important;font-size:13.5px;line-height:1.55;}
.tool{border-radius:18px;padding:16px 18px 13px;margin-bottom:8px;}
.tool b{font-size:16px;}
.focus{background:linear-gradient(150deg,#1d5238,#0f2a1d);border:6px solid #000;box-shadow:0 0 0 1px #3d3d3d;border-radius:14px;padding:20px;}
.focus:before{display:none;}
.focus .kicker{color:#a6d8bb;}
.focus h2{font-family:'Caveat Brush',cursive !important;font-weight:400 !important;font-size:clamp(30px,9vw,40px) !important;letter-spacing:0 !important;line-height:1.05 !important;margin:2px 0 10px !important;color:var(--chalk) !important;}
.focus p{margin:0;font-style:italic;color:#bfe3cc !important;font-size:14px;}
.chip{display:inline-block;margin-top:10px;font:500 11px 'JetBrains Mono',monospace;letter-spacing:.08em;color:#fff;border:1px solid var(--ac);border-radius:999px;padding:5px 11px;}
.tip-box{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 6px;}
.tip-box span{font:500 11px 'JetBrains Mono',monospace;letter-spacing:.06em;color:var(--mute) !important;border:1px solid var(--line);border-radius:999px;padding:6px 12px;}
.tip-box b{color:#fff;}
.note{display:flex;gap:10px;align-items:flex-start;border:1px solid #26352d;border-radius:16px;padding:12px 14px;margin:8px 0;background:#060908;font-size:13.5px;line-height:1.5;}
.note i{flex:none;width:9px;height:9px;border-radius:50%;margin-top:6px;}
.note span{color:#e6ece4 !important;}
.n-ok i{background:#35d07f;box-shadow:0 0 10px #35d07f;} .n-ok{border-color:rgba(53,208,127,.4);}
.n-warn i,.n-err i{background:#ff3347;box-shadow:0 0 10px #ff3347;} .n-warn,.n-err{border-color:rgba(255,51,71,.45);}
.n-info i{background:#3d7bff;box-shadow:0 0 10px #3d7bff;} .n-info{border-color:rgba(61,123,255,.45);}
/* ---------- chat ---------- */
.chat-user{max-width:86%;margin:12px 0 6px auto;padding:12px 16px;border-radius:22px 22px 6px 22px;background:#f3f5ee;color:#000 !important;font-size:14.5px;line-height:1.6;}
.chat-user .chat-label{color:#5d655b !important;}
.chat-ai{max-width:96%;margin:6px auto 16px 0;padding:14px 18px;border-radius:22px 22px 22px 6px;background:var(--card);border:1px solid var(--line);color:var(--soft);font-size:14.5px;line-height:1.7;}
.latest-box{margin:8px 0 16px;padding:18px 20px;border-radius:14px;background:linear-gradient(150deg,#236345,#17432e 60%,#123826);border:8px solid #000;box-shadow:0 0 0 1px #444,0 0 50px rgba(var(--acc-rgb),.25);color:#eef3ea;font-size:15px;line-height:1.75;}
.chat-label{font:500 10px/1 'JetBrains Mono',monospace;letter-spacing:.16em;color:var(--green);margin-bottom:8px;text-transform:uppercase;}
.latest-box .chat-label{color:#b6e5c8;}
.chat-ai b.h,.latest-box b.h{display:block;margin-top:10px;font-family:'Caveat Brush',cursive;font-weight:400;font-size:24px;color:#fff;letter-spacing:.3px;}
.chat-ai pre,.latest-box pre{background:rgba(0,0,0,.55);border:1px solid #2f4a3b;border-radius:12px;padding:12px;overflow-x:auto;font-size:12.5px;color:#d7ead9;white-space:pre-wrap;}
.chat-ai code,.latest-box code{background:rgba(0,0,0,.45);border-radius:6px;padding:1px 6px;font-size:13px;color:#ffd0d5;}
/* ---------- ticker ---------- */
.mq{overflow:hidden;margin:12px -14px 0;padding:5px 0;-webkit-mask-image:linear-gradient(90deg,transparent,#000 12%,#000 88%,transparent);mask-image:linear-gradient(90deg,transparent,#000 12%,#000 88%,transparent);}
.mq-track{display:flex;gap:10px;width:max-content;animation:mq 34s linear infinite;}
.mq.rev .mq-track{animation-direction:reverse;animation-duration:42s;}
.mq-track span{font-family:'Caveat Brush',cursive;font-size:24px;line-height:1.3;color:var(--chalk) !important;padding:0 18px;border:2px solid #000;background:linear-gradient(150deg,#236345,#143e2b);box-shadow:0 0 0 1px #3d3d3d;border-radius:8px;white-space:nowrap;}
.mq-track span:nth-child(4n){color:#ffb3bb !important;}
.mq-track span:nth-child(4n+2){color:#b4cdff !important;}
@keyframes mq{to{transform:translateX(-50%);}}
/* ---------- newton's cradle loader ---------- */
.think{display:flex;align-items:center;gap:18px;padding:16px 20px;border:1px solid #26352d;border-radius:22px;background:#060908;margin:10px 0;}
.think b{display:block;font:800 17px 'Bricolage Grotesque',sans-serif;letter-spacing:-.02em;color:#fff;}
.think small{display:block;color:var(--mute);font-size:12.5px;margin-top:2px;}
.dots:after{content:"";animation:dots 1.4s steps(1) infinite;}
@keyframes dots{0%{content:"";}25%{content:".";}50%{content:"..";}75%{content:"...";}}
.cradle{display:flex;height:56px;flex:none;position:relative;padding:0 3px;}
.cradle:before{content:"";position:absolute;left:0;right:0;top:0;height:3px;border-radius:3px;background:#e9ece7;}
.cradle i{display:block;width:16px;height:52px;position:relative;transform-origin:50% 3px;}
.cradle i:before{content:"";position:absolute;left:50%;top:3px;width:1px;height:30px;background:#7a8279;}
.cradle i:after{content:"";position:absolute;left:0;top:32px;width:16px;height:16px;border-radius:50%;background:radial-gradient(circle at 35% 30%,#fff,#a9b0a7 60%,#4a5048);}
.cradle i:first-child:after{background:radial-gradient(circle at 35% 30%,#c8ffe0,var(--green) 55%,#0a5a30);}
.cradle i:last-child:after{background:radial-gradient(circle at 35% 30%,#fff,var(--acc) 55%,#222);}
.cradle i:first-child{animation:cl 1.6s infinite;}
.cradle i:last-child{animation:cr 1.6s infinite;}
@keyframes cl{0%{transform:rotate(38deg);animation-timing-function:ease-in;}25%{transform:rotate(0);}75%{transform:rotate(0);animation-timing-function:ease-out;}100%{transform:rotate(38deg);}}
@keyframes cr{0%,25%{transform:rotate(0);animation-timing-function:ease-out;}50%{transform:rotate(-38deg);animation-timing-function:ease-in;}75%,100%{transform:rotate(0);}}
.foot{text-align:center;color:var(--mute);font-size:12.5px;line-height:1.7;padding:6px 0 0;}
.foot b{color:#fff;font-family:'Bricolage Grotesque',sans-serif;}
@media (prefers-reduced-motion:reduce){.mq-track,.cradle i,.sb-sign,.sb-ring:before,.modepill i{animation:none !important;}}
</style>
"""
EXTRA_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=Space+Mono:wght@400;700&display=swap');
/* ---------- tools: black base, many accent colours ---------- */
.tool,.card{--acr:243,245,238;}
.t-r{--ac:#ff3347;--acr:255,51,71;} .t-b{--ac:#3d7bff;--acr:61,123,255;} .t-g{--ac:#35d07f;--acr:53,208,127;} .t-y{--ac:#ffb020;--acr:255,176,32;} .t-p{--ac:#a96bff;--acr:169,107,255;}
.tool{background:linear-gradient(115deg,rgba(var(--acr),.16),#000 58%) !important;border:1px solid rgba(var(--acr),.38) !important;}
.tool b{font-family:'Syne',sans-serif !important;letter-spacing:0 !important;}
div[class*="st-key-panel_topic"],div[class*="st-key-panel_planner"],div[class*="st-key-panel_marks"]{background:#000 !important;border:1px solid #2a2a2a !important;}
div[class*="st-key-panel_topic"]{border-top:3px solid #3d7bff !important;}
div[class*="st-key-panel_planner"]{border-top:3px solid #a96bff !important;}
div[class*="st-key-panel_marks"]{border-top:3px solid #ffb020 !important;}
div[class*="st-key-space1_"] button{background:#000 !important;border:1px solid #3d7bff !important;color:#dbe7ff !important;}
div[class*="st-key-space1_"] button:hover{background:#3d7bff !important;color:#fff !important;}
div[class*="st-key-space2_"] button{background:#000 !important;border:1px solid #35d07f !important;color:#d6ffe9 !important;}
div[class*="st-key-space2_"] button:hover{background:#35d07f !important;color:#000 !important;}
div.st-key-space2_yt button{border-color:#ff3347 !important;color:#ffd5d9 !important;}
div.st-key-space2_yt button:hover{background:#ff3347 !important;color:#fff !important;}
div[class*="st-key-space3_"] button{background:#000 !important;border:1px solid #ffb020 !important;color:#ffefcf !important;}
div[class*="st-key-space3_"] button:hover{background:#ffb020 !important;color:#000 !important;}
div[class*="st-key-marksbtn_"] button{background:#000 !important;border:1px solid #a96bff !important;color:#eadcff !important;border-radius:16px !important;min-height:50px !important;font-weight:700 !important;}
div[class*="st-key-marksbtn_"] button:hover{background:#a96bff !important;color:#fff !important;}
div.st-key-marksbtn_plan button{background:#a96bff !important;color:#fff !important;box-shadow:0 10px 28px rgba(169,107,255,.4) !important;}
/* ---------- WhatsApp style composer: pill input + round mic on the right ---------- */
.st-key-composer_row div[data-testid="stHorizontalBlock"]{background:transparent !important;border:0 !important;box-shadow:none !important;padding:0 !important;margin:0 0 10px !important;gap:10px !important;align-items:center !important;}
.st-key-composer_row div[data-testid="stColumn"]:first-child,.st-key-composer_row div[data-testid="column"]:first-child{flex:1 1 auto !important;}
.st-key-composer_row div[data-testid="stColumn"]:last-child,.st-key-composer_row div[data-testid="column"]:last-child{flex:0 0 52px !important;width:52px !important;min-width:52px !important;}
.st-key-composer_row div[data-baseweb="input"],.st-key-composer_row div[data-baseweb="base-input"]{border-radius:999px !important;min-height:52px !important;}
.st-key-composer_row .stTextInput input{padding:14px 20px !important;}
.st-key-composer_row [data-testid="stPopover"] button{width:52px !important;height:52px !important;min-height:52px !important;padding:0 !important;border-radius:50% !important;background:var(--acc) !important;border:0 !important;font-size:21px !important;box-shadow:0 8px 24px rgba(var(--acc-rgb),.45) !important;justify-content:center !important;}
.st-key-composer_row [data-testid="stPopover"] button svg{display:none !important;}
[data-testid="stPopoverBody"]{background:#050806 !important;border:1px solid #26352d !important;border-radius:20px !important;}
/* ---------- 5 tab dock ---------- */
div[data-testid="stHorizontalBlock"]:has(.st-key-nav_sel_btn_Chat) .stButton>button{font-size:10.5px !important;padding:0 !important;}
.st-key-nav_sel_btn_Marks button::before{-webkit-mask-image:url("data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path d='M4 20V10h4v10zM10 20V4h4v16zM16 20v-7h4v7z'/></svg>");mask-image:url("data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path d='M4 20V10h4v10zM10 20V4h4v16zM16 20v-7h4v7z'/></svg>");}
/* ---------- mark analyser ---------- */
.kpis{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:8px 0 14px;}
.kpi{position:relative;overflow:hidden;background:#000;border:1px solid #262626;border-radius:20px;padding:14px 16px 13px 20px;}
.kpi:before{content:"";position:absolute;left:0;top:0;bottom:0;width:5px;background:var(--k);box-shadow:0 0 16px var(--k);}
.kpi small{display:block;font:700 10px 'Space Mono',monospace;letter-spacing:.1em;color:#8a928c;text-transform:uppercase;}
.kpi b{display:block;font:800 26px/1.15 'Syne',sans-serif;color:#fff;margin-top:5px;}
.kpi em{font-style:normal;font-size:12px;font-weight:700;color:var(--k);}
.ins{background:#000;border:1px solid #262626;border-left:4px solid var(--k);border-radius:14px;padding:10px 14px;margin-bottom:8px;color:#cfd6cb;font-size:13.5px;line-height:1.55;}
.ins b{color:#fff;}
.mtable{width:100%;border-collapse:collapse;margin:6px 0 12px;font-size:13px;}
.mtable th{font:700 10px 'Space Mono',monospace;letter-spacing:.08em;text-transform:uppercase;color:#8a928c;text-align:left;padding:8px 6px;border-bottom:1px solid #262626;}
.mtable td{color:#e6ece4;padding:9px 6px;border-bottom:1px solid #151515;}
.mtable td.g{font-weight:800;}
</style>
"""

MODES = {
    "LLM": {"hex": "#3d7bff", "rgb": "61,123,255", "chalk": "#a9c3ff", "label": "LLM Bot", "tag": "Answers from the model's own knowledge.", "name": "LLM"},
    "RAG": {"hex": "#ff3347", "rgb": "255,51,71", "chalk": "#ffadb5", "label": "RAG Bot", "tag": "Answers only from your PDF. Upload one to start.", "name": "RAG"},
}
LOGIN_ACC = {"hex": "#35d07f", "rgb": "53,208,127"}

def inject_theme(hex_c, rgb):
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    st.markdown(EXTRA_CSS, unsafe_allow_html=True)
    st.markdown(FX_CSS, unsafe_allow_html=True)
    st.markdown("<style>:root{--acc:" + hex_c + ";--acc-rgb:" + rgb + ";}</style>", unsafe_allow_html=True)

_FONTS = "@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,700;12..96,800&family=Manrope:wght@500;700&family=Caveat+Brush&family=JetBrains+Mono:wght@500&family=Syne:wght@700;800&family=Space+Mono:wght@400;700&family=Unbounded:wght@600;800&display=swap');"

HERO_HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
__FONTS__
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:transparent;font-family:'Manrope',sans-serif;overflow:hidden}
.stage{position:relative;height:100%;border-radius:28px;overflow:hidden;background:#000;border:1px solid #1b241f}
canvas{position:absolute;inset:0;width:100%;height:100%}
.glow{position:absolute;left:50%;top:44%;width:420px;height:420px;margin:-210px 0 0 -210px;background:radial-gradient(circle,rgba(__RGB__,.30),transparent 62%);animation:breathe 4s ease-in-out infinite alternate}
@keyframes breathe{from{opacity:.55;transform:scale(.92)}to{opacity:1;transform:scale(1.06)}}
.nail{position:absolute;top:-5px;left:50%;width:13px;height:13px;margin-left:-6px;border-radius:50%;background:#fff;box-shadow:0 0 16px rgba(255,255,255,.8);z-index:6}
.swing{position:absolute;top:0;left:0;right:0;margin:0 auto;width:min(90%,400px);transform-origin:50% 0;animation:swing 5.4s ease-in-out infinite alternate;z-index:3}
@keyframes swing{from{transform:rotate(-3.6deg)}to{transform:rotate(3.6deg)}}
.ropes{display:block;width:100%;height:46px}
.ropes line{stroke:#d3d8d0;stroke-width:2.4;stroke-linecap:round}
.board{position:relative;margin-top:-2px;background:linear-gradient(155deg,#256a48 0%,#1b5139 52%,#133b29 100%);border:12px solid #040504;border-radius:10px;box-shadow:0 0 0 1.5px #4b4f4b,0 30px 70px rgba(0,0,0,.85),0 0 80px rgba(__RGB__,.34),inset 0 0 50px rgba(0,0,0,.40);padding:8px 10px 20px;text-align:center}
.board:before{content:"";position:absolute;inset:0;background:radial-gradient(ellipse at 18% 22%,rgba(255,255,255,.08),transparent 55%),radial-gradient(ellipse at 82% 78%,rgba(255,255,255,.07),transparent 55%);pointer-events:none}
.title{font-family:'Caveat Brush',cursive;font-size:clamp(34px,10.5vw,44px);line-height:1.05;color:#f3f5ee;text-shadow:0 0 2px rgba(255,255,255,.55);clip-path:inset(0 100% 0 0);animation:write 1.6s steps(18,end) .3s both}
.badge{display:inline-block;position:relative;font-family:'Caveat Brush',cursive;font-size:clamp(20px,5.6vw,24px);color:__CHALK__;margin-top:0;clip-path:inset(0 100% 0 0);animation:write 1s steps(10,end) 1.6s both}
.ul{display:block;margin:0 auto;width:46%;height:9px;overflow:visible}
.ul path{fill:none;stroke:__CHALK__;stroke-width:3;stroke-linecap:round;stroke-dasharray:240;stroke-dashoffset:240;animation:draw .9s ease-out 2.4s forwards}
svg.scene{display:block;width:100%;height:auto;margin-top:6px;overflow:visible}
.scene text{font-family:'Caveat Brush',cursive;fill:#eef3ea;font-size:14px}
.scene .ch{fill:none;stroke:#eef3ea;stroke-width:1.6;stroke-linecap:round;stroke-linejoin:round}
.scene .ac{fill:none;stroke:__CHALK__;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}
.tray{position:absolute;left:8%;right:8%;bottom:-19px;height:10px;background:#cfd2cc;border-radius:0 0 6px 6px;box-shadow:0 4px 8px rgba(0,0,0,.5)}
.tray i{position:absolute;top:-5px;height:7px;border-radius:3px}
.tray .c1{left:14%;width:20px;background:#fff}.tray .c2{left:34%;width:15px;background:__CHALK__}.tray .c3{right:16%;width:22px;background:#f2e48c}
.hang{position:relative;margin-top:18px;display:flex;flex-direction:column;align-items:center;transform-origin:50% 0;animation:swing2 3.2s ease-in-out -1s infinite alternate}
@keyframes swing2{from{transform:rotate(-10deg)}to{transform:rotate(10deg)}}
.hang svg{display:block;width:60px;height:22px}.hang line{stroke:#c0c4bd;stroke-width:1.6}
.tag{background:#000;color:#fff;border:1.5px solid __HEX__;border-radius:16px;padding:11px 22px 12px;text-align:center;min-width:160px;max-width:280px;box-shadow:0 14px 34px rgba(0,0,0,.8),0 0 28px rgba(__RGB__,.38)}
.tag b{display:block;font:800 18px 'Unbounded',sans-serif;letter-spacing:.01em;color:#fff}
.tag span{display:block;font:400 10.5px 'Space Mono',monospace;color:#c9d1ca;margin-top:4px;line-height:1.5;letter-spacing:.02em}
.d{animation:draw .9s ease-out forwards}
@keyframes write{from{clip-path:inset(0 100% 0 0)}to{clip-path:inset(0 0 0 0)}}
@keyframes draw{to{stroke-dashoffset:0}}
@keyframes fade{to{opacity:1}}
.fi{opacity:0;animation:fade .7s ease forwards}
@media (prefers-reduced-motion:reduce){*{animation:none!important}.title,.badge{clip-path:none!important}.fi{opacity:1!important}.ul path,.d{stroke-dashoffset:0!important}}
</style></head><body><div class="stage"><canvas id="bg"></canvas><div class="glow"></div><div class="nail"></div>
<div class="swing">
<svg class="ropes" viewBox="0 0 300 46" preserveAspectRatio="none"><line x1="150" y1="0" x2="30" y2="46"/><line x1="150" y1="0" x2="270" y2="46"/></svg>
<div class="board"><div class="title">NeuroDocs</div><div class="badge">__LABEL__</div>
<svg class="ul" viewBox="0 0 200 9" preserveAspectRatio="none"><path d="M4 5 C 40 1, 80 9, 120 4 S 176 3, 196 5"/></svg>
<svg class="scene" id="scene" viewBox="0 0 300 120"></svg>
<div class="tray"><i class="c1"></i><i class="c2"></i><i class="c3"></i></div></div>
<div class="hang"><svg viewBox="0 0 60 22"><line x1="30" y1="0" x2="12" y2="22"/><line x1="30" y1="0" x2="48" y2="22"/></svg><div class="tag"><b>__T1__</b><span>__T2__</span></div></div>
</div></div>
<script>
(function(){
var MODE="__MODE__",CH="__CHALK__",NS="http://www.w3.org/2000/svg",S=document.getElementById('scene');
var reduce=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
function el(t,a,p){var e=document.createElementNS(NS,t);for(var k in a)e.setAttribute(k,a[k]);(p||S).appendChild(e);return e}
function ln(x1,y1,x2,y2,cls,delay,w){var l=el('line',{x1:x1,y1:y1,x2:x2,y2:y2,class:cls+' d'});var L=Math.hypot(x2-x1,y2-y1)+1;l.style.strokeDasharray=L;l.style.strokeDashoffset=L;l.style.animationDelay=delay+'s';if(w)l.style.strokeWidth=w;return l}
function path(d,cls,delay,len){var p=el('path',{d:d,class:cls+' d'});p.style.strokeDasharray=len||200;p.style.strokeDashoffset=len||200;p.style.animationDelay=delay+'s';return p}
function txt(x,y,s,anchor,delay){var t=el('text',{x:x,y:y,'text-anchor':anchor||'start',class:'fi'});t.textContent=s;t.style.animationDelay=delay+'s';return t}
function pulse(d,dur,begin,col){var c=el('circle',{r:3.2,fill:col||CH});var m=document.createElementNS(NS,'animateMotion');m.setAttribute('path',d);m.setAttribute('dur',dur+'s');m.setAttribute('begin',begin+'s');m.setAttribute('repeatCount','indefinite');c.appendChild(m)}
if(MODE=="LLM"){
 var xs=[74,118,162,206],ys=[[34,60,86],[20,46,72,98],[20,46,72,98],[42,78]],d=2.0;
 txt(4,64,'prompt','start',1.9);ln(40,60,64,60,'ch',2.0);
 for(var i=0;i<3;i++){for(var j=0;j<ys[i].length;j++){for(var k=0;k<ys[i+1].length;k++){ln(xs[i],ys[i][j],xs[i+1],ys[i+1][k],(i+j+k)%5==0?'ac':'ch',d+(i*.35)+Math.random()*.4).style.opacity=(i+j+k)%5==0?.95:.38;}}}
 for(var i=0;i<4;i++){for(var j=0;j<ys[i].length;j++){var c=el('circle',{cx:xs[i],cy:ys[i][j],r:5,fill:'#1a4d37',stroke:i==3?CH:'#eef3ea','stroke-width':1.8,class:'fi'});c.style.animationDelay=(d+i*.3)+'s';}}
 txt(250,32,'answer','middle',4.0);
 var ws=[44,34,40];
 for(var i=0;i<3;i++){var r=el('rect',{x:228,y:42+i*13,width:0,height:5,rx:2.5,fill:CH});var a=document.createElementNS(NS,'animate');a.setAttribute('attributeName','width');a.setAttribute('values','0;'+ws[i]+';'+ws[i]+';0');a.setAttribute('keyTimes','0;.5;.85;1');a.setAttribute('dur','4s');a.setAttribute('begin',(4+i*.5)+'s');a.setAttribute('repeatCount','indefinite');r.appendChild(a);}
 ln(218,60,222,60,'ch',3.6);
 if(!reduce){for(var q=0;q<5;q++){var p='M'+xs[0]+' '+ys[0][q%3];for(var i=1;i<4;i++){p+=' L'+xs[i]+' '+ys[i][(q+i*2)%ys[i].length];}pulse(p,2.2+q*.35,4+q*.55);}}
 txt(150,116,'predicts one token at a time','middle',4.6);
} else {
 txt(30,104,'PDF','middle',1.8);
 path('M12 18 h26 l10 10 v44 h-36 z','ch',1.8,170);path('M38 18 v10 h10','ch',2.2,30);
 for(var i=0;i<4;i++){ln(19,40+i*8,41,40+i*8,'ch',2.3+i*.1);}
 ln(54,52,74,52,'ch',2.6);path('M70 47 L76 52 L70 57','ch',2.8,30);
 for(var i=0;i<3;i++){var y=16+i*28;var hi=(i==1);path('M84 '+y+' h36 v22 h-36 z',hi?'ac':'ch',2.9+i*.25,130);ln(89,y+8,112,y+8,hi?'ac':'ch',3.4+i*.2);ln(89,y+15,105,y+15,hi?'ac':'ch',3.5+i*.2);}
 var hl=el('rect',{x:84,y:44,width:36,height:22,rx:2,fill:CH,opacity:.0});var an=document.createElementNS(NS,'animate');an.setAttribute('attributeName','opacity');an.setAttribute('values','0;.4;0');an.setAttribute('dur','2.4s');an.setAttribute('begin','4.2s');an.setAttribute('repeatCount','indefinite');hl.appendChild(an);
 txt(102,112,'chunks','middle',3.6);
 var g=el('g',{class:'fi'});g.style.animationDelay='3.8s';
 var m=el('g',{},g);
 el('circle',{cx:140,cy:55,r:12,class:'ac',fill:'rgba(255,255,255,.06)'},m);ln(149,64,160,76,'ac',0,3.4);
 if(!reduce){var at=document.createElementNS(NS,'animateTransform');at.setAttribute('attributeName','transform');at.setAttribute('type','translate');at.setAttribute('values','0,-28;0,0;0,28;0,0;0,-28');at.setAttribute('dur','5.5s');at.setAttribute('repeatCount','indefinite');m.appendChild(at);}
 txt(144,112,'search','middle',3.8);
 ln(166,55,186,55,'ch',4.0);path('M182 50 L188 55 L182 60','ch',4.2,30);
 var nd=[[198,38],[216,32],[224,56],[208,78],[192,62]];
 for(var i=0;i<5;i++){for(var j=i+1;j<5;j++){ln(nd[i][0],nd[i][1],nd[j][0],nd[j][1],'ac',4.3+i*.1).style.opacity=.7;}}
 for(var i=0;i<5;i++){var c=el('circle',{cx:nd[i][0],cy:nd[i][1],r:4.5,fill:'#1a4d37',stroke:CH,'stroke-width':1.8,class:'fi'});c.style.animationDelay=(4.4+i*.1)+'s';}
 txt(208,112,'LLM','middle',4.6);
 ln(232,56,248,56,'ch',4.8);path('M244 51 L250 56 L244 61','ch',5,30);
 path('M254 34 h40 a4 4 0 0 1 4 4 v36 a4 4 0 0 1 -4 4 h-40 a4 4 0 0 1 -4 -4 v-36 a4 4 0 0 1 4 -4 z','ch',5,190);
 var ws=[30,24,28];
 for(var i=0;i<3;i++){var r=el('rect',{x:258,y:44+i*10,width:0,height:4,rx:2,fill:CH});var a=document.createElementNS(NS,'animate');a.setAttribute('attributeName','width');a.setAttribute('values','0;'+ws[i]+';'+ws[i]+';0');a.setAttribute('keyTimes','0;.5;.85;1');a.setAttribute('dur','4s');a.setAttribute('begin',(5.5+i*.5)+'s');a.setAttribute('repeatCount','indefinite');r.appendChild(a);}
 txt(274,112,'answer','middle',5.2);
}
})();
(function(){
var c=document.getElementById('bg'),x=c.getContext('2d'),MODE="__MODE__",RGB="__RGB__";
var W,H,dpr=Math.min(window.devicePixelRatio||1,2),items=[];
var reduce=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
var words=['the','AI','token','why','learn','0.97','predict','model','next','?','answer','context'];
function size(){W=c.clientWidth;H=c.clientHeight;c.width=W*dpr;c.height=H*dpr;x.setTransform(dpr,0,0,dpr,0,0);items=[];
 var n=MODE=="LLM"?Math.round(W/12):Math.round(W/26);
 for(var i=0;i<n;i++){items.push({x:Math.random()*W,y:Math.random()*H,v:.18+Math.random()*.5,t:words[i%words.length],s:10+Math.random()*7,a:.12+Math.random()*.4,r:Math.random()*6.28,vr:(Math.random()-.5)*.02,w:13+Math.random()*10,h:17+Math.random()*12,hot:Math.random()<.22});}}
function frame(){
 x.clearRect(0,0,W,H);
 for(var i=0;i<items.length;i++){var o=items[i];
  if(MODE=="LLM"){o.y-=o.v;if(o.y<-20){o.y=H+10;o.x=Math.random()*W}
   x.font=o.s+'px "JetBrains Mono",monospace';x.fillStyle='rgba('+RGB+','+o.a+')';x.fillText(o.t,o.x,o.y);}
  else{o.y+=o.v*.8;o.r+=o.vr;if(o.y>H+30){o.y=-30;o.x=Math.random()*W}
   x.save();x.translate(o.x,o.y);x.rotate(o.r);
   x.fillStyle=o.hot?'rgba('+RGB+',.22)':'rgba(255,255,255,.05)';x.strokeStyle=o.hot?'rgba('+RGB+',.7)':'rgba(255,255,255,.2)';x.lineWidth=1;
   x.fillRect(-o.w/2,-o.h/2,o.w,o.h);x.strokeRect(-o.w/2,-o.h/2,o.w,o.h);
   x.fillStyle=o.hot?'rgba('+RGB+',.8)':'rgba(255,255,255,.22)';x.fillRect(-o.w/2+3,-o.h/2+4,o.w-6,1.4);x.fillRect(-o.w/2+3,-o.h/2+8,o.w-9,1.4);x.fillRect(-o.w/2+3,-o.h/2+12,o.w-6,1.4);
   x.restore();}}
 if(!reduce)requestAnimationFrame(frame);
}
size();frame();window.addEventListener('resize',function(){size();if(reduce)frame();});
})();
</script></body></html>"""

LOGIN_HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
__FONTS__
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:transparent;font-family:'Manrope',sans-serif;overflow:hidden}
.stage{position:relative;height:100%;border-radius:28px;overflow:hidden;background:#000;border:1px solid #1b241f}
canvas{position:absolute;inset:0;width:100%;height:100%}
.spot{position:absolute;left:50%;top:48%;width:380px;height:380px;margin:-190px 0 0 -190px;background:radial-gradient(circle,rgba(53,208,127,.26),transparent 64%)}
.swing{position:absolute;top:0;left:0;right:0;margin:0 auto;width:214px;transform-origin:50% 0;animation:swing 4.6s ease-in-out infinite alternate;z-index:3}
@keyframes swing{from{transform:rotate(-6deg)}to{transform:rotate(6deg)}}
.nail{position:absolute;top:-5px;left:50%;width:13px;height:13px;margin-left:-6px;border-radius:50%;background:#fff;box-shadow:0 0 16px #fff;z-index:6}
.strap{width:30px;height:64px;margin:0 auto;background:repeating-linear-gradient(180deg,#1d5238 0 13px,#256a48 13px 26px);border:2px solid #000;border-radius:3px;box-shadow:0 0 0 1px #444}
.clip{width:38px;height:18px;margin:-2px auto 0;border-radius:5px 5px 9px 9px;background:linear-gradient(#f0f0f0,#8c8c8c);border:2px solid #000;position:relative;z-index:2}
.card{position:relative;margin:-7px auto 0;width:210px;height:278px;border-radius:20px;background:#f3f5ee;color:#000;border:3px solid #000;box-shadow:0 0 0 1.5px #555,0 30px 60px rgba(0,0,0,.8),0 0 70px rgba(53,208,127,.30);overflow:hidden;text-align:center}
.slot{position:absolute;top:9px;left:50%;width:46px;height:9px;margin-left:-23px;border-radius:9px;background:#000;z-index:2}
.head{height:78px;background:linear-gradient(150deg,#256a48,#143e2b);border-bottom:3px solid #000;padding-top:26px}
.head b{display:block;font-family:'Caveat Brush',cursive;font-weight:400;font-size:30px;color:#f3f5ee;line-height:1}
.head span{display:block;font:500 9px 'JetBrains Mono',monospace;letter-spacing:.22em;color:#a6d8bb;margin-top:4px}
.photo{position:relative;width:78px;height:78px;margin:-14px auto 0;border-radius:50%}
.photo:before{content:"";position:absolute;inset:0;border-radius:50%;background:conic-gradient(#35d07f,#3d7bff,#ff3347,#35d07f);animation:spin 4s linear infinite}
.photo i{position:absolute;inset:4px;border-radius:50%;background:#0a0f0c;overflow:hidden}
.photo svg{position:absolute;inset:0;width:100%;height:100%}
@keyframes spin{to{transform:rotate(360deg)}}
.nm small{display:block;font:500 9px 'JetBrains Mono',monospace;letter-spacing:.2em;color:#6a746a;margin-top:10px}
.nm b{display:block;font:800 25px/1.1 'Bricolage Grotesque',sans-serif;letter-spacing:-.04em;margin-top:3px}
.cur{display:inline-block;width:2px;height:21px;background:#35d07f;margin-left:3px;vertical-align:-3px;animation:blink 1s steps(1) infinite}
@keyframes blink{50%{opacity:0}}
.holo{height:9px;width:150px;margin:12px auto 0;border-radius:6px;background:linear-gradient(90deg,#3d7bff,#35d07f,#ff3347,#3d7bff);background-size:300% 100%;animation:holo 3s linear infinite}
@keyframes holo{to{background-position:-300% 0}}
.bar{height:26px;width:150px;margin:11px auto 0;background:repeating-linear-gradient(90deg,#000 0 2px,transparent 2px 4px,#000 4px 5px,transparent 5px 8px,#000 8px 11px,transparent 11px 13px)}
@media (prefers-reduced-motion:reduce){*{animation:none!important}}
</style></head><body><div class="stage"><canvas id="rain"></canvas><div class="spot"></div><div class="nail"></div>
<div class="swing"><div class="strap"></div><div class="clip"></div>
<div class="card"><div class="slot"></div><div class="head"><b>NeuroDocs</b><span>STUDENT PASS</span></div>
<div class="photo"><i><svg viewBox="0 0 80 80"><circle cx="40" cy="31" r="14" fill="#f3f5ee"/><path d="M12 80c2-20 14-28 28-28s26 8 28 28z" fill="#f3f5ee"/></svg></i></div>
<div class="nm"><small>NAME</small><b>Learner<span class="cur"></span></b></div>
<div class="holo"></div><div class="bar"></div></div></div></div>
<script>
(function(){
var c=document.getElementById('rain'),x=c.getContext('2d');
var W,H,dpr=Math.min(window.devicePixelRatio||1,2),cols=[],fs=16;
var reduce=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
var chars='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+-=<>?%$#@&*';
function size(){W=c.clientWidth;H=c.clientHeight;c.width=W*dpr;c.height=H*dpr;x.setTransform(dpr,0,0,dpr,0,0);x.fillStyle='#000';x.fillRect(0,0,W,H);
 cols=[];var n=Math.floor(W/fs);for(var i=0;i<n;i++)cols.push(Math.random()*-40);}
var last=0;
function frame(ts){
 if(ts-last>55||reduce){last=ts;
  x.fillStyle='rgba(0,0,0,.13)';x.fillRect(0,0,W,H);
  x.font='700 '+fs+'px "JetBrains Mono",monospace';
  for(var i=0;i<cols.length;i++){var ch=chars.charAt(Math.floor(Math.random()*chars.length));
   var px=i*fs,py=cols[i]*fs;
   x.fillStyle=Math.random()<.04?'#ffffff':'rgba(53,208,127,.75)';
   x.fillText(ch,px,py);
   if(py>H&&Math.random()>.965)cols[i]=0;cols[i]+=1;}}
 if(!reduce)requestAnimationFrame(frame);
}
size();if(reduce){for(var k=0;k<40;k++)frame(100*k+100);}else requestAnimationFrame(frame);
window.addEventListener('resize',size);
})();
</script></body></html>"""

# --- LEVEL TRACK (XP ladder + counters) ---
LEVEL_HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
__FONTS__
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:transparent;font-family:'Manrope',sans-serif}
.p{height:100%;padding:16px 20px 0;border:1px solid #213329;border-radius:28px;background:linear-gradient(160deg,rgba(29,82,56,.38),#050806 70%);position:relative;overflow:hidden}
.row{display:flex;justify-content:space-between;align-items:flex-end}
small{font:500 10px 'JetBrains Mono',monospace;letter-spacing:.16em;color:#88a591;text-transform:uppercase}
h2{margin:5px 0 0;font:800 30px/1 'Bricolage Grotesque',sans-serif;letter-spacing:-.045em;color:#fff}
.xp{text-align:right}.xp b{font:800 34px/1 'Bricolage Grotesque',sans-serif;letter-spacing:-.05em;color:#fff}.xp span{font:500 11px 'JetBrains Mono',monospace;color:#88a591;margin-left:4px}
.track{position:relative;height:50px;margin:16px 6px 0}
.line{position:absolute;left:0;right:0;top:12px;height:6px;border-radius:6px;background:#0e1a13;border:1px solid #223328}
.fill{position:absolute;left:0;top:12px;height:6px;border-radius:6px;background:linear-gradient(90deg,#35d07f,__HEX__);width:0;animation:grow 1.5s cubic-bezier(.2,.7,.2,1) .2s forwards;box-shadow:0 0 14px __HEX__}
@keyframes grow{to{width:__PCT__%}}
.dot{position:absolute;top:7px;width:16px;height:16px;margin-left:-8px;border-radius:50%;background:#0a120d;border:2px solid #2c4034}
.dot.on{background:#35d07f;border-color:#b9f3d3;box-shadow:0 0 12px #35d07f}
.lb{position:absolute;top:30px;font:500 10px 'JetBrains Mono',monospace;color:#7e9486;transform:translateX(-50%);white-space:nowrap}
.mk{position:absolute;top:2px;left:0;width:26px;height:26px;margin-left:-13px;border-radius:50%;background:#fff;box-shadow:0 0 0 4px rgba(__RGB__,.35),0 0 24px __HEX__;animation:mv 1.5s cubic-bezier(.2,.7,.2,1) .2s forwards}
.mk:after{content:"";position:absolute;inset:-8px;border-radius:50%;border:2px solid __HEX__;animation:ping 1.8s ease-out infinite}
@keyframes mv{to{left:__PCT__%}}
@keyframes ping{from{transform:scale(.7);opacity:.9}to{transform:scale(1.5);opacity:0}}
.st{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:6px}
.t{border:1px solid #223328;border-radius:16px;padding:9px 12px;background:rgba(0,0,0,.45)}
.t b{display:block;font:800 21px/1 'Bricolage Grotesque',sans-serif;letter-spacing:-.04em;color:#fff}
.t span{display:block;font-size:11px;color:#88a591;margin-top:4px}
@media (prefers-reduced-motion:reduce){*{animation:none!important}.fill{width:__PCT__%}.mk{left:__PCT__%}}
</style></head><body><div class="p">
<div class="row"><div><small>Level</small><h2>__LEVEL__</h2></div><div class="xp"><b data-n="__XP__">0</b><span>XP</span></div></div>
<div class="track"><div class="line"></div><div class="fill"></div>
<i class="dot" id="d0" style="left:0%"></i><i class="dot" id="d1" style="left:20%"></i><i class="dot" id="d2" style="left:50%"></i><i class="dot" id="d3" style="left:100%"></i>
<span class="lb" style="left:3%">Beginner</span><span class="lb" style="left:20%">Learning</span><span class="lb" style="left:50%">Inter.</span><span class="lb" style="left:94%">Advanced</span>
<div class="mk"></div></div>
<div class="st"><div class="t"><b data-n="__Q__">0</b><span>Questions</span></div><div class="t"><b data-n="__QZ__">0</b><span>Quizzes</span></div><div class="t"><b data-n="__ST__">0</b><span>Day streak</span></div></div>
</div>
<script>
var xp=__XPC__;[0,20,50,100].forEach(function(t,i){if(xp>=t)document.getElementById('d'+i).className='dot on'});
document.querySelectorAll('[data-n]').forEach(function(e){var n=+e.dataset.n,t0=null;
 var reduce=window.matchMedia('(prefers-reduced-motion: reduce)').matches;
 if(reduce){e.textContent=n;return}
 function s(ts){if(!t0)t0=ts;var k=Math.min((ts-t0)/1100,1);e.textContent=Math.round(n*(1-Math.pow(1-k,3)));if(k<1)requestAnimationFrame(s)}
 requestAnimationFrame(s)});
</script></body></html>"""

BANNER_HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
__FONTS__
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:transparent;font-family:'Manrope',sans-serif}
.w{position:relative;height:100%;display:flex;align-items:center;justify-content:space-between;gap:8px;padding:0 20px;border:9px solid #040504;border-radius:14px;background:linear-gradient(155deg,#256a48,#17462f 60%,#123826);box-shadow:0 0 0 1.5px #4b4f4b,0 18px 40px rgba(0,0,0,.7),inset 0 0 40px rgba(0,0,0,.35);overflow:hidden}
.w:before{content:"";position:absolute;inset:0;background:radial-gradient(ellipse at 20% 25%,rgba(255,255,255,.08),transparent 55%),radial-gradient(ellipse at 85% 80%,rgba(255,255,255,.06),transparent 55%)}
.tx{position:relative;z-index:1}
.k{font:500 10px/1 'JetBrains Mono',monospace;letter-spacing:.16em;text-transform:uppercase;color:#a6d8bb}
h1{margin:8px 0 6px;font:400 clamp(32px,10vw,42px)/1 'Caveat Brush',cursive;color:#f3f5ee;text-shadow:0 0 2px rgba(255,255,255,.5)}
p{margin:0;color:#c3e6d1;font-size:12.5px;line-height:1.45;max-width:190px}
svg{position:relative;z-index:1;flex:none;width:126px;height:112px;overflow:visible}
.sp{animation:spin linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.ln{fill:#f3f5ee;opacity:.25;animation:lit 3.2s ease-in-out infinite}
@keyframes lit{0%,100%{opacity:.25}40%{opacity:1}}
.laser{animation:scan 3.2s ease-in-out infinite alternate;filter:drop-shadow(0 0 5px #ff6b7a)}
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
var CW='#f3f5ee',CR='#ff8f9b',CB='#9dbcff',CY='#f2e48c';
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
if(kind=='gears'){gear(46,70,38,10,CW,9,false);gear(103,40,26,7,CB,6.3,true);gear(97,95,19,6,CR,4.7,true);}
if(kind=='scan'){
 el('rect',{x:16,y:4,width:86,height:108,rx:9,fill:'rgba(0,0,0,.35)',stroke:CW,'stroke-opacity':.7,'stroke-width':1.8});
 var ws=[60,44,64,38,56,48,62];
 for(var i=0;i<ws.length;i++){var r=el('rect',{x:28,y:18+i*13,width:ws[i],height:5,rx:2.5,class:'ln'});r.style.animationDelay=(i*.4)+'s';}
 var l=el('g',{class:'laser'});el('rect',{x:8,y:14,width:102,height:3,rx:1.5,fill:CR},l);
 var pts=[[122,24],[126,58],[120,92]];
 for(var i=0;i<pts.length;i++){el('line',{x1:102,y1:30+i*30,x2:pts[i][0],y2:pts[i][1],stroke:CB,'stroke-opacity':.8,'stroke-width':1.2});
  var c=el('circle',{cx:pts[i][0],cy:pts[i][1],r:4,fill:i==1?CR:CB,class:'nd'});c.style.animationDelay=(i*.5)+'s';}
}
if(kind=='film'){
 var g=el('g',{transform:'rotate(-10 66 58)'});
 el('rect',{x:-30,y:30,width:200,height:56,fill:'rgba(0,0,0,.45)',stroke:CW,'stroke-opacity':.6,'stroke-width':1.4},g);
 var m=el('g',{class:'film'},g);
 for(var i=0;i<10;i++){var x0=-30+i*36;
  el('rect',{x:x0+6,y:42,width:24,height:32,rx:3,fill:i%3==0?CR:(i%3==1?CB:CW),opacity:.3},m);
  el('rect',{x:x0+10,y:33,width:8,height:5,rx:1.5,fill:CW,opacity:.85},m);
  el('rect',{x:x0+10,y:78,width:8,height:5,rx:1.5,fill:CW,opacity:.85},m);}
 el('circle',{cx:66,cy:58,r:21,fill:'none',stroke:CW,'stroke-width':2,class:'ring'});
 el('circle',{cx:66,cy:58,r:22,fill:CW});
 el('path',{d:'M59 47 L78 58 L59 69 Z',fill:'#17462f'});
}
if(kind=='voice'){
 var cols=[CR,CW,CB];
 for(var i=0;i<12;i++){var h=[50,84,64,100,72,92,58,96,68,80,52,70][i];
  var b=el('rect',{x:6+i*10.5,y:58-h/2,width:6,height:h,rx:3,fill:cols[i%3],class:'bar'});b.style.animationDelay=(i*.09)+'s';b.style.animationDuration=(0.8+(i%4)*.18)+'s';}
}
</script></body></html>"""

LOGO = "<svg width='28' height='28' viewBox='0 0 30 30'><circle cx='8' cy='9' r='3.4' fill='#35d07f'/><circle cx='22' cy='7' r='3.4' fill='var(--acc)'/><circle cx='15' cy='22' r='3.4' fill='#fff'/><path d='M8 9L22 7L15 22Z' fill='none' stroke='#fff' stroke-opacity='.6' stroke-width='1.2'/></svg>"

def show_html(tpl, height, **kw):
    out = tpl.replace("__FONTS__", _FONTS)
    for k, v in kw.items():
        out = out.replace("__" + k + "__", str(v))
    components.html(out, height=height)

def hero(mode_key, t1, t2):
    m = MODES[mode_key]
    show_html(HERO_HTML, 470, MODE=mode_key, HEX=m["hex"], RGB=m["rgb"], CHALK=m["chalk"], LABEL=m["label"], T1=_html.escape(t1), T2=_html.escape(t2))

def banner(kind, kicker, title, sub):
    show_html(BANNER_HTML, 150, KIND=kind, KICKER=_html.escape(kicker), TITLE=_html.escape(title), SUB=_html.escape(sub))

def ticker():
    topics = ["Python", "Gen AI", "RAG", "LLM", "PDF Chat", "Mock Test", "Flashcards", "Study Plan", "Voice Answers", "YouTube Summary", "Interview Prep"]
    chips = "".join("<span>" + t + "</span>" for t in topics)
    chips2 = "".join("<span>" + t + "</span>" for t in reversed(topics))
    st.markdown("<div class='mq'><div class='mq-track'>" + chips + chips + "</div></div><div class='mq rev'><div class='mq-track'>" + chips2 + chips2 + "</div></div>", unsafe_allow_html=True)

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

def note(kind, msg):
    st.markdown("<div class='note n-" + kind + "'><i></i><span>" + _html.escape(str(msg)) + "</span></div>", unsafe_allow_html=True)

def pill(on, text):
    return "<span class='pill " + ("on" if on else "") + "'><i></i>" + text + "</span>"

def panel(name):
    try:
        return st.container(border=True, key="panel_" + name)
    except TypeError:
        try:
            return st.container(border=True)
        except TypeError:
            return st.container()

def fmt(text):
    t = _html.escape(str(text))
    t = re.sub(r"```(?:\w+)?\n?(.*?)```", lambda m: "<pre>" + m.group(1).replace("\n", "&#10;") + "</pre>", t, flags=re.S)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?m)^#{1,6}\s*(.+)$", r"<b class='h'>\1</b>", t)
    t = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", t)
    parts = re.split(r"(<pre>.*?</pre>)", t, flags=re.S)
    return "".join(p if p.startswith("<pre>") else p.replace("\n", "<br>") for p in parts)

# ============================================================
#  SESSION STATE
# ============================================================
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
if "marks_df" not in st.session_state:
    st.session_state.marks_df = pd.DataFrame([
        {"Subject": "Maths", "Obtained": 78.0, "Max": 100.0},
        {"Subject": "Science", "Obtained": 84.0, "Max": 100.0},
        {"Subject": "English", "Obtained": 66.0, "Max": 100.0},
        {"Subject": "Hindi", "Obtained": 58.0, "Max": 100.0},
        {"Subject": "Social Science", "Obtained": 72.0, "Max": 100.0},
    ])
if "exam_history" not in st.session_state:
    st.session_state.exam_history = []
for _k, _v in {"tool_view": None, "quiz": None, "cards": None, "focus_sessions": 0, "shown_mode": None, "typed_sig": ""}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v
if "badges_seen" not in st.session_state:
    st.session_state.badges_seen = set()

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

def send_on_enter():
    q = st.session_state.get("main_chat_input_main", "").strip()
    if q:
        st.session_state.pending_q = q
        st.session_state.main_chat_input_main = ""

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

# ============================================================
#  v2 : mode-switch cinematic, RAG pipeline, badges, live tools
# ============================================================
PALETTE = ["#3d7bff", "#35d07f", "#ffb020", "#ff3347", "#a96bff", "#22d3ee", "#ff7ac6", "#c6f432", "#ff8a3d", "#7dd3fc"]
TOOL_COLORS = {"b": "#3d7bff", "g": "#35d07f", "r": "#ff3347", "y": "#ffb020", "p": "#a96bff", "c": "#22d3ee"}
TOOLBTN_CSS = "<style>" + "".join(
    'div[class*="st-key-tgb_%s_"] button{background:#000 !important;border:1px solid %s !important;color:#fff !important;min-height:40px !important;font-size:12px !important;border-radius:12px !important;margin-top:-2px;}'
    'div[class*="st-key-tgb_%s_"] button:hover{background:%s !important;color:#000 !important;}' % (k, v, k, v)
    for k, v in TOOL_COLORS.items()) + "</style>"

FX_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Unbounded:wght@600;800&family=Space+Mono:wght@400;700&display=swap');
.t-c{--ac:#22d3ee;--acr:34,211,238;}
.section-title{font-family:'Unbounded',sans-serif !important;font-weight:800 !important;font-size:15px !important;letter-spacing:0 !important;}
.tool b,.kpi b{font-family:'Unbounded',sans-serif !important;}
/* ---------- tool tiles ---------- */
.tile{position:relative;overflow:hidden;background:radial-gradient(130px 100px at 100% 0,rgba(var(--acr),.32),transparent 70%),#050505;border:1px solid rgba(var(--acr),.45);border-radius:22px;padding:14px 14px 12px;min-height:132px;margin-bottom:6px;box-shadow:0 12px 30px rgba(0,0,0,.6),inset 0 1px 0 rgba(255,255,255,.06);}
.tile .ic{width:42px;height:42px;border-radius:14px;display:grid;place-items:center;font-size:22px;background:rgba(var(--acr),.18);border:1px solid rgba(var(--acr),.55);box-shadow:0 0 22px rgba(var(--acr),.4);margin-bottom:10px;}
.tile b{display:block;font:800 12.5px/1.25 'Unbounded',sans-serif;color:#fff;margin-bottom:5px;}
.tile span{display:block;color:#8d968f !important;font-size:11.5px;line-height:1.45;}
.tile i.tg{position:absolute;right:10px;top:10px;font:700 8px 'Space Mono',monospace;letter-spacing:.12em;font-style:normal;text-transform:uppercase;color:rgb(var(--acr));border:1px solid rgba(var(--acr),.6);border-radius:99px;padding:2px 7px;}
.st-key-toolgrid div[data-testid="stHorizontalBlock"]{background:transparent !important;border:0 !important;box-shadow:none !important;padding:0 !important;margin:0 0 8px !important;gap:10px !important;}
.st-key-toolgrid div[data-testid="stColumn"],.st-key-toolgrid div[data-testid="column"]{flex:1 1 0% !important;min-width:0 !important;}
.st-key-quizbox div[role="radiogroup"]{flex-direction:column !important;flex-wrap:nowrap !important;}
.st-key-quizbox div[role="radiogroup"]>label{width:100% !important;border-radius:14px !important;}
/* ---------- mode switch cinematic ---------- */
.modefx{position:fixed;inset:0;z-index:99999;pointer-events:none;display:grid;place-items:center;overflow:hidden;background:radial-gradient(circle at 50% 50%,rgba(var(--fx),.55),rgba(0,0,0,.97) 68%);animation:fxlife 2s ease-in-out forwards;}
@keyframes fxlife{0%{opacity:0}12%{opacity:1}72%{opacity:1}100%{opacity:0;visibility:hidden}}
.modefx:before{content:"";position:absolute;inset:-10px 0;background:repeating-linear-gradient(0deg,rgba(255,255,255,.06) 0 1px,transparent 1px 4px);animation:fxscan .8s linear infinite;}
@keyframes fxscan{to{transform:translateY(8px)}}
.modefx .ring{position:absolute;width:140px;height:140px;border-radius:50%;border:3px solid rgb(var(--fx));animation:fxring 1.6s ease-out infinite;}
.modefx .ring.r2{animation-delay:.55s}
@keyframes fxring{from{transform:scale(.4);opacity:.95}to{transform:scale(6);opacity:0}}
.modefx .core{position:relative;text-align:center;animation:fxpop .75s cubic-bezier(.2,1.4,.4,1) both;}
@keyframes fxpop{from{transform:scale(.4) rotate(-6deg);opacity:0;filter:blur(10px)}to{transform:none;opacity:1;filter:none}}
.modefx .big{font:800 clamp(56px,18vw,104px)/1 'Unbounded',sans-serif;color:#fff;letter-spacing:-.02em;text-shadow:0 0 44px rgb(var(--fx)),4px 0 rgba(255,51,71,.75),-4px 0 rgba(61,123,255,.75);animation:fxglitch .5s steps(2) 3;}
@keyframes fxglitch{0%{transform:translateX(0)}30%{transform:translateX(-5px) skewX(6deg)}60%{transform:translateX(5px) skewX(-6deg)}100%{transform:none}}
.modefx .sub{margin-top:16px;font:700 11.5px 'Space Mono',monospace;letter-spacing:.28em;color:#fff;text-transform:uppercase;}
.modefx .chips{margin-top:16px;display:flex;gap:8px;justify-content:center;flex-wrap:wrap;}
.modefx .chips span{font:700 10px 'Space Mono',monospace;letter-spacing:.12em;color:#fff;border:1px solid rgba(var(--fx),.9);background:rgba(var(--fx),.2);border-radius:99px;padding:5px 12px;text-transform:uppercase;}
/* ---------- RAG pipeline ---------- */
.pipe{display:flex;align-items:center;gap:4px;background:#000;border:1px solid rgba(var(--acc-rgb),.5);border-radius:22px;padding:16px 10px;margin:10px 0;box-shadow:0 0 30px rgba(var(--acc-rgb),.15);}
.pipe .st{flex:1;text-align:center;opacity:.35;transition:all .3s;}
.pipe .st.on{opacity:1;}
.pipe .dot{width:40px;height:40px;border-radius:50%;margin:0 auto 7px;display:grid;place-items:center;font-size:18px;background:#0b0b0b;border:2px solid #333;}
.pipe .st.on .dot{border-color:var(--acc);box-shadow:0 0 20px rgba(var(--acc-rgb),.8);}
.pipe .st.now .dot{animation:pipepulse .9s ease-in-out infinite;}
@keyframes pipepulse{50%{transform:scale(1.18)}}
.pipe small{display:block;font:700 9px 'Space Mono',monospace;color:#cfd6cb;letter-spacing:.08em;text-transform:uppercase;}
.pipe .ln{flex:0 0 12px;height:2px;background:#333;margin-bottom:22px;}
.pipe .ln.on{background:var(--acc);box-shadow:0 0 8px var(--acc);}
.src{display:inline-flex;align-items:center;gap:6px;font:700 10.5px 'Space Mono',monospace;color:#fff;border:1px solid rgba(var(--acc-rgb),.75);background:rgba(var(--acc-rgb),.15);border-radius:99px;padding:5px 11px;margin:8px 6px 0 0;}
/* ---------- badges ---------- */
.badges{display:flex;gap:9px;overflow-x:auto;padding:6px 2px 12px;margin:0 0 4px;scrollbar-width:none;}
.bdg{flex:0 0 auto;width:92px;text-align:center;background:#050505;border:1px solid #222;border-radius:18px;padding:11px 6px;opacity:.4;filter:grayscale(1);}
.bdg.on{opacity:1;filter:none;border-color:var(--bc);box-shadow:0 0 24px color-mix(in srgb,var(--bc) 40%,transparent);}
.bdg i{display:block;font-style:normal;font-size:25px;}
.bdg b{display:block;margin-top:5px;font:700 9px 'Space Mono',monospace;letter-spacing:.05em;color:#fff;}
/* ---------- quiz ---------- */
.qcard{background:#000;border:1px solid #262626;border-left:4px solid var(--k);border-radius:18px;padding:14px 16px;margin:14px 0 6px;}
.qcard small{display:block;font:700 9.5px 'Space Mono',monospace;letter-spacing:.14em;color:var(--k);margin-bottom:5px;}
.qcard b{display:block;font:700 14.5px/1.45 'Manrope',sans-serif;color:#fff;}
.qcard .ex{margin-top:8px;font-size:12.5px;color:#9aa39c;line-height:1.5;}
.qcard .yr{margin-top:8px;font-size:12.5px;color:#cfd6cb;}
.scorebox{display:flex;align-items:center;gap:16px;background:#000;border:1px solid #262626;border-radius:24px;padding:16px;margin:8px 0 12px;}
.scorebox b{display:block;font:800 18px 'Unbounded',sans-serif;color:#fff;}
.scorebox span{display:block;color:#9aa39c !important;font-size:13px;margin-top:4px;line-height:1.5;}
</style>
"""

def pipe_html(step):
    steps = [("📄", "Your PDF"), ("🔎", "Search"), ("🧠", "LLM"), ("✨", "Answer")]
    out = "<div class='pipe'>"
    for i, (ic, lab) in enumerate(steps, 1):
        cls = "on" if i <= step else ""
        if i == step:
            cls += " now"
        out += "<div class='st " + cls + "'><div class='dot'>" + ic + "</div><small>" + lab + "</small></div>"
        if i < len(steps):
            out += "<div class='ln " + ("on" if i < step else "") + "'></div>"
    return out + "</div>"

def modefx_html(mode_key):
    if mode_key == "RAG":
        rgb, big, sub, chips = "255,51,71", "RAG", "Reading your PDF", ["Retrieval", "Citations", "Grounded"]
    else:
        rgb, big, sub, chips = "61,123,255", "LLM", "General knowledge brain", ["Reasoning", "Creative", "Fast"]
    return ("<div class='modefx' style='--fx:" + rgb + "'><div class='ring'></div><div class='ring r2'></div><div class='core'><div class='big'>" + big
            + "</div><div class='sub'>" + sub + "</div><div class='chips'>" + "".join("<span>" + c + "</span>" for c in chips) + "</div></div></div>")

def badge_list():
    a = st.session_state.analytics
    return [
        ("First Ask", "💬", "#3d7bff", a["questions"] >= 1),
        ("Curious", "🔥", "#ff3347", a["questions"] >= 10),
        ("Quiz Whiz", "🧪", "#35d07f", a["quizzes"] >= 1),
        ("Quiz Master", "🏆", "#ffb020", a["quizzes"] >= 3),
        ("PDF Pro", "📄", "#22d3ee", st.session_state.doc_name != "No Document"),
        ("Analyst", "📊", "#a96bff", len(st.session_state.exam_history) >= 1),
        ("Focused", "⏱️", "#ff7ac6", st.session_state.focus_sessions >= 1),
        ("Power 100", "⚡", "#c6f432", a["xp"] >= 100),
    ]

def badges_html():
    items = badge_list()
    seen = st.session_state.badges_seen
    for name, _, _, ok in items:
        if ok and name not in seen:
            seen.add(name)
            try:
                st.toast("Badge unlocked: " + name)
            except Exception:
                pass
    return "<div class='badges'>" + "".join(
        "<div class='bdg " + ("on" if ok else "") + "' style='--bc:" + col + "'><i>" + ic + "</i><b>" + nm.upper() + "</b></div>"
        for nm, ic, col, ok in items) + "</div>"

def score_ring(pct, color):
    return ("<svg width='110' height='110' viewBox='0 0 120 120'><circle cx='60' cy='60' r='50' stroke='#1a1a1a' stroke-width='10' fill='none'/>"
            "<circle cx='60' cy='60' r='50' stroke='" + color + "' stroke-width='10' fill='none' stroke-linecap='round' transform='rotate(-90 60 60)' stroke-dasharray='0 314'>"
            "<animate attributeName='stroke-dasharray' from='0 314' to='" + str(round(pct / 100 * 314)) + " 314' dur='1.2s' fill='freeze'/></circle>"
            "<text x='60' y='68' text-anchor='middle' fill='#fff' font-size='24' font-weight='800' font-family='Unbounded,sans-serif'>" + str(pct) + "%</text></svg>")

def llm_json(prompt):
    raw = call_groq_llm(prompt, GROQ_KEY, st.session_state.model_name, 0.4)
    txt = re.sub(r"```(?:json)?", "", raw).strip()
    m = re.search(r"\[.*\]", txt, flags=re.S)
    if not m:
        return None, raw
    try:
        return json.loads(m.group(0)), raw
    except Exception:
        return None, raw

def valid_quiz(items):
    out = []
    for it in items or []:
        try:
            opts = [str(o) for o in it["options"]]
            ans = int(it["answer"])
            if len(opts) >= 2 and 0 <= ans < len(opts) and str(it["q"]).strip():
                out.append({"q": str(it["q"]).strip(), "options": opts[:4], "answer": ans if ans < 4 else 0, "explain": str(it.get("explain", ""))})
        except Exception:
            continue
    return out

def valid_cards(items):
    out = []
    for it in items or []:
        try:
            q, a = str(it["q"]).strip(), str(it["a"]).strip()
            if q and a:
                out.append({"q": q, "a": a})
        except Exception:
            continue
    return out

FLASH_HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
__FONTS__
*{box-sizing:border-box}html,body{margin:0;background:transparent;font-family:'Manrope',sans-serif;color:#fff}
.top{display:flex;justify-content:space-between;font:700 11px 'Space Mono',monospace;letter-spacing:.1em;color:#9aa39c;margin:4px 6px 10px}
.scene{perspective:1100px;height:250px}
.card{position:relative;width:100%;height:100%;transform-style:preserve-3d;transition:transform .7s cubic-bezier(.2,.9,.3,1.1);cursor:pointer}
.card.flip{transform:rotateY(180deg)}
.face{position:absolute;inset:0;backface-visibility:hidden;-webkit-backface-visibility:hidden;border-radius:26px;padding:22px 20px;display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center;border:1px solid rgba(__RGB__,.65)}
.front{background:radial-gradient(240px 160px at 85% 0,rgba(__RGB__,.38),transparent 70%),#050505;box-shadow:0 20px 50px rgba(0,0,0,.7),0 0 40px rgba(__RGB__,.22)}
.back{transform:rotateY(180deg);background:linear-gradient(150deg,#1d5238,#0d2a1c);border-color:#35d07f}
.face small{font:700 10px 'Space Mono',monospace;letter-spacing:.25em;color:rgba(255,255,255,.6);margin-bottom:12px}
.face p{margin:0;font:700 17px/1.45 'Manrope',sans-serif;max-height:170px;overflow:auto}
.face em{position:absolute;bottom:14px;font:400 10px 'Space Mono',monospace;color:rgba(255,255,255,.45);font-style:normal}
.ctl{display:flex;gap:8px;margin-top:14px}
button{flex:1;border:1px solid #2a2a2a;background:#000;color:#fff;border-radius:14px;padding:13px 4px;font:800 12px 'Manrope',sans-serif;cursor:pointer}
button.g{border-color:#35d07f;color:#d6ffe9}button.r{border-color:#ff3347;color:#ffd5d9}button:active{transform:scale(.95)}
.prog{height:6px;border-radius:9px;background:#111;margin-top:12px;overflow:hidden}.prog i{display:block;height:100%;width:0;background:linear-gradient(90deg,__HEX__,#35d07f);transition:width .4s}
</style></head><body>
<div class="top"><span id="cnt"></span><span id="known"></span></div>
<div class="scene"><div class="card" id="card"><div class="face front"><small>QUESTION</small><p id="q"></p><em>tap to flip</em></div><div class="face back"><small>ANSWER</small><p id="a"></p></div></div></div>
<div class="ctl"><button id="prev">&#9664;</button><button class="r" id="again">&#8635; Again</button><button class="g" id="got">&#10003; Got it</button><button id="next">&#9654;</button></div>
<div class="prog"><i id="bar"></i></div>
<script>
var D=__DATA__,i=0,known={};
var card=document.getElementById('card');
function show(){card.classList.remove('flip');
document.getElementById('q').textContent=D[i].q;document.getElementById('a').textContent=D[i].a;
document.getElementById('cnt').textContent='CARD '+(i+1)+' / '+D.length;
var k=Object.keys(known).length;document.getElementById('known').textContent='KNOWN '+k+' / '+D.length;
document.getElementById('bar').style.width=(k/D.length*100)+'%';}
function go(d){i=(i+d+D.length)%D.length;show();}
card.onclick=function(){card.classList.toggle('flip')};
document.getElementById('prev').onclick=function(){go(-1)};
document.getElementById('next').onclick=function(){go(1)};
document.getElementById('got').onclick=function(){known[i]=1;go(1)};
document.getElementById('again').onclick=function(){delete known[i];go(1)};
show();
</script></body></html>"""

FOCUS_HTML = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
__FONTS__
*{box-sizing:border-box}html,body{margin:0;background:transparent;font-family:'Manrope',sans-serif;color:#fff;text-align:center}
.modes{display:flex;gap:8px;justify-content:center;margin:6px 0 10px}
.modes button{border:1px solid #2a2a2a;background:#000;color:#cfd6cb;border-radius:99px;padding:8px 14px;font:800 11px 'Space Mono',monospace;cursor:pointer}
.modes button.on{border-color:__HEX__;color:#fff;background:rgba(__RGB__,.22)}
.ring{position:relative;width:230px;height:230px;margin:0 auto}
.ring svg{transform:rotate(-90deg)}
.ring .t{position:absolute;inset:0;display:grid;place-items:center;font:800 46px 'Unbounded',sans-serif}
.ring .t small{display:block;font:700 10px 'Space Mono',monospace;letter-spacing:.3em;color:#9aa39c;margin-top:-34px}
.run .ring{animation:breathe 3s ease-in-out infinite}
@keyframes breathe{50%{filter:drop-shadow(0 0 22px __HEX__)}}
.ctl{display:flex;gap:10px;margin:14px 0 4px}
.ctl button{flex:1;border:1px solid #2a2a2a;background:#000;color:#fff;border-radius:16px;padding:14px;font:800 13px 'Manrope',sans-serif;cursor:pointer}
.ctl button.go{background:__HEX__;border-color:__HEX__}
</style></head><body><div id="root">
<div class="modes"><button class="on" data-m="1500">FOCUS 25</button><button data-m="300">SHORT 5</button><button data-m="900">LONG 15</button></div>
<div class="ring"><svg width="230" height="230"><circle cx="115" cy="115" r="100" stroke="#171717" stroke-width="12" fill="none"/><circle id="arc" cx="115" cy="115" r="100" stroke="__HEX__" stroke-width="12" fill="none" stroke-linecap="round" stroke-dasharray="628.3" stroke-dashoffset="0"/></svg><div class="t"><div><span id="tm">25:00</span><small id="lb">FOCUS</small></div></div></div>
<div class="ctl"><button class="go" id="go">Start</button><button id="rs">Reset</button></div>
</div><script>
var C=628.3,total=1500,left=1500,tid=null,root=document.getElementById('root');
function draw(){var m=Math.floor(left/60),s=left%60;document.getElementById('tm').textContent=(m<10?'0':'')+m+':'+(s<10?'0':'')+s;
document.getElementById('arc').style.strokeDashoffset=C*(1-left/total);}
function beep(){try{var a=new (window.AudioContext||window.webkitAudioContext)(),o=a.createOscillator();o.connect(a.destination);o.frequency.value=880;o.start();setTimeout(function(){o.stop()},500);}catch(e){}}
function stop(){clearInterval(tid);tid=null;root.classList.remove('run');document.getElementById('go').textContent='Start';}
document.getElementById('go').onclick=function(){
if(tid){stop();return;}
if(left<=0){left=total;}
root.classList.add('run');this.textContent='Pause';
tid=setInterval(function(){left--;draw();if(left<=0){stop();document.getElementById('lb').textContent='DONE - CLAIM XP BELOW';beep();}},1000);};
document.getElementById('rs').onclick=function(){stop();left=total;document.getElementById('lb').textContent='FOCUS';draw();};
var bs=document.querySelectorAll('.modes button');
for(var i=0;i<bs.length;i++){bs[i].onclick=function(){stop();for(var j=0;j<bs.length;j++)bs[j].classList.remove('on');this.classList.add('on');total=parseInt(this.getAttribute('data-m'));left=total;document.getElementById('lb').textContent=total==1500?'FOCUS':(total==300?'SHORT BREAK':'LONG BREAK');draw();}}
draw();
</script></body></html>"""

TIMER_HTML = """<!doctype html><html><head><meta charset="utf-8"><style>
__FONTS__
html,body{margin:0;background:transparent;font-family:'Space Mono',monospace;color:#fff}
.w{display:flex;align-items:center;gap:12px;background:#000;border:1px solid #262626;border-radius:16px;padding:10px 14px}
.t{font:800 20px 'Unbounded',sans-serif;min-width:78px}.b{flex:1;height:8px;border-radius:9px;background:#151515;overflow:hidden}.b i{display:block;height:100%;width:100%;background:linear-gradient(90deg,__HEX__,#ffb020)}
</style></head><body><div class="w"><span class="t" id="t">--:--</span><div class="b"><i id="b"></i></div></div><script>
var left=__SECS__,total=__TOTAL__;
function d(){var m=Math.floor(left/60),s=left%60;document.getElementById('t').textContent=(m<10?'0':'')+m+':'+(s<10?'0':'')+s;document.getElementById('b').style.width=(left/total*100)+'%';}
d();setInterval(function(){if(left>0){left--;d();}else{document.getElementById('t').textContent='TIME UP';}},1000);
</script></body></html>"""

TOOLS = [
    {"id": "quiz", "cat": "Study", "icon": "🧪", "title": "Smart Quiz", "desc": "AI MCQs you answer here and get scored.", "tone": "b", "tag": "live", "view": "quiz"},
    {"id": "flash", "cat": "Study", "icon": "🃏", "title": "Flip Cards", "desc": "3D flashcards. Tap to flip, track what you know.", "tone": "c", "tag": "live", "view": "flash"},
    {"id": "notes", "cat": "Study", "icon": "📝", "title": "Exam Notes", "desc": "Headings, definitions and examples.", "tone": "g", "tag": "ai", "prompt": lambda x: f"Make exam notes on {x or 'Python'} with headings, definitions, examples, important points. Simple English."},
    {"id": "mind", "cat": "Study", "icon": "🧠", "title": "Mind Map", "desc": "Full topic in a tree. See the big picture.", "tone": "p", "tag": "ai", "prompt": lambda x: f"Make mind map for {x or 'Gen AI'} in tree format with branches. Simple English."},
    {"id": "teach", "cat": "Study", "icon": "👩‍🏫", "title": "Teach Me", "desc": "Friendly teacher, step by step.", "tone": "b", "tag": "ai", "prompt": lambda x: f"Teach me {x or 'Gen AI'} from zero in simple English with examples, step by step. Like a friendly teacher."},
    {"id": "eli", "cat": "Study", "icon": "🧒", "title": "Explain Simply", "desc": "Explain like I am 10 years old.", "tone": "y", "tag": "ai", "prompt": lambda x: f"Explain {x or 'Gen AI'} like I am 10 years old. Use a real life example and a short story."},
    {"id": "doubt", "cat": "Study", "icon": "🙋", "title": "Doubt Solver", "desc": "Stuck? Get a step by step solution.", "tone": "r", "tag": "ai", "prompt": lambda x: f"I have a doubt in {x or 'my subject'}. Ask me nothing, just explain the most common doubts students have in it and solve each step by step."},
    {"id": "impq", "cat": "Study", "icon": "🎯", "title": "Important Qs", "desc": "Most likely exam questions with answers.", "tone": "g", "tag": "ai", "prompt": lambda x: f"Give 8 most important exam questions with short model answers on {x or 'Python'}. Simple English."},
    {"id": "viva", "cat": "Study", "icon": "🗣️", "title": "Viva Practice", "desc": "Examiner style oral questions.", "tone": "c", "tag": "ai", "prompt": lambda x: f"Act as a strict but kind examiner. Ask me 6 viva questions on {x or 'Gen AI'} and give model answers at the end."},
    {"id": "summary", "cat": "Summary", "icon": "⚡", "title": "Quick Summary", "desc": "10 simple points for fast revision.", "tone": "g", "tag": "ai", "prompt": lambda x: f"Make summary of {x or 'Gen AI'} in 10 simple points with headings. Simple English."},
    {"id": "cheat", "cat": "Summary", "icon": "📌", "title": "Cheat Sheet", "desc": "Key formulas and points on one page.", "tone": "y", "tag": "ai", "prompt": lambda x: f"Make a one page cheat sheet for {x or 'Python'}: key formulas, rules, syntax and common mistakes."},
    {"id": "code", "cat": "Summary", "icon": "💻", "title": "Code Explainer", "desc": "Line by line in simple English.", "tone": "b", "tag": "ai", "prompt": lambda x: f"Explain code concept {x or 'Python function'} in simple English line by line with example."},
    {"id": "yt", "cat": "Summary", "icon": "▶️", "title": "YouTube Notes", "desc": "Link to summary, quiz and notes.", "tone": "r", "tag": "video", "view": "youtube"},
    {"id": "interview", "cat": "Career", "icon": "🎤", "title": "Interview Qs", "desc": "10 Q and A for fresher jobs.", "tone": "y", "tag": "ai", "prompt": lambda x: f"Make 10 interview questions and answers on {x or 'Gen AI'} for fresher job. Simple English."},
    {"id": "project", "cat": "Career", "icon": "🚀", "title": "Project Ideas", "desc": "5 portfolio projects with steps.", "tone": "p", "tag": "ai", "prompt": lambda x: f"Give 5 best project ideas on {x or 'Python'} for portfolio to get job. With steps and tools. Simple English."},
    {"id": "resume", "cat": "Career", "icon": "📄", "title": "Resume Builder", "desc": "Fresher resume template.", "tone": "c", "tag": "ai", "prompt": lambda x: f"Make a professional resume template for {x or 'Gen AI Engineer'} fresher. Include Summary, Skills, Projects, Education, Contact. Simple English."},
    {"id": "grammar", "cat": "Career", "icon": "✍️", "title": "Grammar Fixer", "desc": "Original, corrected and why.", "tone": "g", "tag": "ai", "prompt": lambda x: f"Fix grammar and make this sentence better in simple English: {x or 'My English sentence'}. Show original, corrected, and why."},
    {"id": "essay", "cat": "Career", "icon": "📖", "title": "Essay Writer", "desc": "200 word essay, simple English.", "tone": "y", "tag": "ai", "prompt": lambda x: f"Write a simple 200 word essay on {x or 'My School'} in Simple English for school student."},
    {"id": "career", "cat": "Career", "icon": "🧭", "title": "Career Guide", "desc": "Skills, jobs and a clear roadmap.", "tone": "r", "tag": "ai", "prompt": lambda x: f"I want to build career in {x or 'Gen AI'}. Give full career plan: what to learn, what jobs, salary, skills, roadmap. Simple English."},
    {"id": "focus", "cat": "Focus", "icon": "⏱️", "title": "Focus Timer", "desc": "Pomodoro ring. Finish a session, earn XP.", "tone": "r", "tag": "live", "view": "focus"},
    {"id": "planner", "cat": "Focus", "icon": "🗓️", "title": "Study Planner", "desc": "Pick days and hours, AI builds your plan.", "tone": "p", "tag": "ai", "view": "planner"},
    {"id": "marks", "cat": "Marks", "icon": "📊", "title": "Mark Analyser", "desc": "Pie, bar, progress line and grade.", "tone": "y", "tag": "new", "view": "marks"},
]
TOOL_CATS = ["All", "Study", "Summary", "Career", "Focus", "Marks"]

def tile_html(t):
    return ("<div class='tile t-" + t["tone"] + "'><i class='tg'>" + t["tag"] + "</i><div class='ic'>" + t["icon"] + "</div><b>"
            + _html.escape(t["title"]) + "</b><span>" + _html.escape(t["desc"]) + "</span></div>")

def sources_html(msg):
    srcs = msg.get("sources") or []
    if not srcs:
        return ""
    pages = sorted({s["page"] for s in srcs if s.get("page")})
    return ("<div><span class='src'>🔒 Grounded in " + str(len(srcs)) + " passages</span>"
            + "".join("<span class='src'>📄 Page " + str(p) + "</span>" for p in pages) + "</div>")

def show_sources(msg):
    srcs = msg.get("sources") or []
    if not srcs:
        return
    st.markdown(sources_html(msg), unsafe_allow_html=True)
    with st.expander("See retrieved passages"):
        for s in srcs:
            st.markdown("<div class='favchip'><b>Page " + str(s.get("page", "?")) + "</b><br>" + _html.escape(s["text"]) + "...</div>", unsafe_allow_html=True)

def show_chat():
    st.markdown("### Chat")
    st.caption("Your message on the right, the AI answer on the board.")
    if not st.session_state.chat:
        st.markdown(card("No chat yet", "Ask a question above.<br>Try: Teach me Gen AI, or Teach me Python.", "g"), unsafe_allow_html=True)
        return
    chat = st.session_state.chat
    notes_txt = "# NeuroDocs notes\n\n" + "\n\n".join(("**You:** " if m["role"] == "user" else "**AI:** ") + m["content"] for m in chat)
    st.download_button("Download chat as notes (.md)", notes_txt.encode("utf-8"), file_name="neurodocs_notes.md", mime="text/markdown", key="marksbtn_notes", use_container_width=True)
    for i in range(len(chat) - 1, -1, -2):
        ai_msg = chat[i] if chat[i]["role"] == "assistant" else None
        user_msg = chat[i - 1] if i - 1 >= 0 and chat[i - 1]["role"] == "user" else None
        if ai_msg is None and chat[i]["role"] == "user":
            st.markdown(f"<div class='chat-user'><div class='chat-label'>You</div>{fmt(chat[i]['content'])}</div>", unsafe_allow_html=True)
            st.markdown("<div class='chat-ai'><div class='chat-label'>NeuroDocs AI</div>Thinking...</div>", unsafe_allow_html=True)
            continue
        if user_msg:
            st.markdown(f"<div class='chat-user'><div class='chat-label'>You</div>{fmt(user_msg['content'])}</div>", unsafe_allow_html=True)
        if ai_msg:
            if i == len(chat) - 1:
                def latest_box(body):
                    return "<div class='latest-box'><div class='chat-label'>NeuroDocs AI - latest</div>" + body + "</div>"
                sig = hashlib.md5(ai_msg["content"].encode("utf-8")).hexdigest()
                if st.session_state.get("typed_sig") != sig and len(ai_msg["content"]) < 3000:
                    slot = st.empty()
                    words = ai_msg["content"].split(" ")
                    step = max(2, len(words) // 40)
                    for k in range(step, len(words) + step, step):
                        slot.markdown(latest_box(fmt(" ".join(words[:k]))), unsafe_allow_html=True)
                        time.sleep(0.03)
                    st.session_state.typed_sig = sig
                else:
                    st.markdown(latest_box(fmt(ai_msg["content"])), unsafe_allow_html=True)
                show_sources(ai_msg)
                act = seg_box(f"chat_act_{i}", ["Copy", "Favourite", "Listen"])
                if act == "Copy":
                    st.toast("Long press on answer to copy.")
                if act == "Favourite":
                    if st.button("Save to Favourites", key=f"fav_btn_{i}"):
                        st.session_state.favourites.append(ai_msg['content'][:100])
                        note("ok", "Saved to favourites.")
                if act == "Listen":
                    if st.button("Play Voice", key=f"listen_btn_{i}"):
                        audio_bytes = speak_text_fast(ai_msg['content'])
                        if audio_bytes:
                            autoplay_audio(audio_bytes)
            else:
                st.markdown(f"<div class='chat-ai'><div class='chat-label'>NeuroDocs AI</div>{fmt(ai_msg['content'])}</div>", unsafe_allow_html=True)
                show_sources(ai_msg)
is_rag = st.session_state.bot_mode != "LLM Bot"
mode_key = "RAG" if is_rag else "LLM"
if not st.session_state.user:
    inject_theme(LOGIN_ACC["hex"], LOGIN_ACC["rgb"])
else:
    inject_theme(MODES[mode_key]["hex"], MODES[mode_key]["rgb"])
    if st.session_state.shown_mode is not None and st.session_state.shown_mode != mode_key:
        st.markdown(modefx_html(mode_key), unsafe_allow_html=True)
    st.session_state.shown_mode = mode_key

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
#  LOGIN  (student-pass scene + chalk form)
# ============================================================
if not st.session_state.user:
    show_html(LOGIN_HTML, 440)
    st.markdown("<div class='section-title' style='text-align:center;margin-top:20px'>Show your pass.</div><div class='section-sub' style='text-align:center'>Your personal AI study buddy. Sign in once and your study journey is saved.</div>", unsafe_allow_html=True)
    if st.button("One Click Login - Direct Entry", key="direct_login_btn_main", use_container_width=True, type="primary"):
        st.session_state.user = "Viraj"
        st.session_state.goal = "Top in Exam"
        note("ok", "Welcome Viraj!")
        time.sleep(0.5)
        st.rerun()
    st.markdown("<p style='text-align:center;color:#58645c !important;margin:12px 0'>or sign in with a name</p>", unsafe_allow_html=True)
    with panel("login"):
        st.markdown("<div class='kicker g'>New here? Same form creates your account</div>", unsafe_allow_html=True)
        name = st.text_input("Your Name", placeholder="e.g. Viraj", key="login_name_input")
        pin = st.text_input("Create Any Password", type="password", placeholder="e.g. mysecret123", key="login_pin_input")
        goals = ["Top in Exam", "Learn Coding", "Board Exam", "Competitive Exam", "Learn English", "Become Gen AI Engineer"]
        goal_pick = st.radio("Your Goal", goals, key="login_goal_select")
        if st.button("Login or Signup - It is FREE", key="login_signup_btn_main", use_container_width=True, type="primary"):
            if name.strip() and len(pin.strip()) >= 1:
                hashed = hashlib.sha256(pin.strip().encode()).hexdigest()
                row = user_db.execute("SELECT * FROM users WHERE name=?", (name.strip(),)).fetchone()
                if row:
                    if row[1] == hashed:
                        st.session_state.user = name.strip()
                        st.session_state.goal = goal_pick
                        st.rerun()
                    else:
                        note("err", "Wrong password. Enter the correct password or use a new name.")
                else:
                    user_db.execute("INSERT INTO users VALUES (?,?)", (name.strip(), hashed))
                    user_db.commit()
                    st.session_state.user = name.strip()
                    st.session_state.goal = goal_pick
                    st.rerun()
            else:
                note("warn", "Please enter your name and a password.")
    st.markdown(pill(bool(GROQ_KEY), "API key active - ready" if GROQ_KEY else "API key not found - add it in Secrets or the sidebar"), unsafe_allow_html=True)
    st.markdown(card("What you get", "Unlimited questions - YouTube summary - PDF chat with RAG<br>Mock test with timer - Study plan - Flashcards<br>Saved chats - Daily goal and XP points", "g"), unsafe_allow_html=True)
    ticker()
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
M = MODES[mode_key]

st.markdown(f"<div class='appbar'><div class='brand'>{LOGO}NeuroDocs</div><div class='abr'><span class='modepill'><i></i>{M['name']} mode</span><span class='xpchip'>{xp} XP</span></div></div>", unsafe_allow_html=True)

# ---- the big LLM / RAG switch ----
brain_pick = seg_box("brain_sel", ["LLM", "RAG"])
if brain_pick == "LLM" and st.session_state.bot_mode != "LLM Bot":
    switch_to_llm()
if brain_pick == "RAG" and st.session_state.bot_mode != "RAG Bot (PDF)":
    switch_to_rag()
st.markdown(f"<div class='modeinfo'><b>{M['label']}</b><span>{M['tag']}</span></div>", unsafe_allow_html=True)

hero(mode_key, "Hi, " + str(st.session_state.user), "Level: " + level + "  |  Goal: " + str(st.session_state.goal))
ticker()

focus_list = ["Gen AI Roadmap - Day 1: Python Basics", "Python - Variables and Loops", "LLM - What is LLM?", "RAG - How PDF Chat Works", "Interview Prep - Top 5 Questions"]
focus_today = focus_list[st.session_state.analytics["questions"] % len(focus_list)]
quotes = ["Small steps every day make a big future.", "Consistency beats motivation.", "Learn today, lead tomorrow.", "Your future is built today."]
quote_today = quotes[st.session_state.analytics["questions"] % len(quotes)]
st.markdown(f"<div style='height:16px'></div><div class='focus'><div class='kicker'>Today's focus</div><h2>{focus_today}</h2><p>\"{quote_today}\"</p><span class='chip'>GOAL: {_html.escape(str(st.session_state.goal))}</span></div>", unsafe_allow_html=True)

a_real = st.session_state.analytics
show_html(LEVEL_HTML, 215, XP=a_real["xp"], XPC=min(a_real["xp"], 100), PCT=min(a_real["xp"], 100), Q=a_real["questions"], QZ=a_real["quizzes"], ST=a_real["streak"], LEVEL=level, HEX=M["hex"], RGB=M["rgb"])
st.caption(f"XP Progress: {xp} / 100 - {xp_percent}% to next level")
section("Badges", "Unlock them by learning.")
st.markdown(badges_html(), unsafe_allow_html=True)

st.session_state.quick_pick = seg_box("quick_pick", ["Learn", "Practice", "Plan"])
if st.session_state.quick_pick == "Learn":
    st.markdown(card("Learn now", "Pick a trending question below in Chat and start.<br>Easy and fast.", "b"), unsafe_allow_html=True)
if st.session_state.quick_pick == "Practice":
    st.markdown(card("Practice now", "Open Tools and try Smart Quiz.<br>Get scored and earn XP.", "r"), unsafe_allow_html=True)
if st.session_state.quick_pick == "Plan":
    st.markdown(card("Plan now", "Open Tools and try Study Planner.<br>Plan your week.", "g"), unsafe_allow_html=True)

challenges = ["What is Python? Explain in 3 lines.", "What is Gen AI? Give 2 examples.", "What is RAG? Explain simply.", "What is LLM? Explain simply."]
day_chal = challenges[a_real["questions"] % len(challenges)]
st.markdown(f"<div class='challenge t-g'><div class='kicker g'>Daily challenge</div><b style='font:800 20px/1.2 Bricolage Grotesque,sans-serif;color:#fff;letter-spacing:-.025em'>{day_chal}</b><br><span class='chip'>+10 XP</span></div>", unsafe_allow_html=True)
if st.button("Take Daily Challenge", key="daily_chal_btn"):
    set_pending(day_chal + " This is my daily challenge, give answer and give me next challenge also.")

# ============================================================
#  SIDEBAR
# ============================================================
with st.sidebar:
    uname = str(st.session_state.user)
    st.markdown(f"<div class='sb-profile'><div class='sb-ring'><span>{_html.escape(uname[:1].upper())}</span></div><div style='flex:1'><b>{_html.escape(uname)}</b><small>{level.upper()} - {xp} XP</small><div class='sb-xp'><i style='width:{max(xp_percent,4)}%'></i></div></div></div>", unsafe_allow_html=True)
    st.markdown("<div class='sb-sign'><span>keep going!</span></div>", unsafe_allow_html=True)
    if st.button("Logout", key="logout_btn_main"):
        save_current_session()
        st.session_state.user = None
        st.rerun()

    with st.expander("API and keys"):
        st.markdown(pill(bool(SECRET_KEY), "Secret key found" if SECRET_KEY else "Secret key not found") + pill(bool(GROQ_KEY), "Active key ready" if GROQ_KEY else "No key found"), unsafe_allow_html=True)
        manual = st.text_input("Manual API Key - Paste Your Groq Key Here", type="password", value=st.session_state.manual_key, key="manual_key_input_sidebar", placeholder="gsk_...")
        if manual != st.session_state.manual_key:
            st.session_state.manual_key = manual
            note("ok", "Manual key saved.")
            st.rerun()
        if st.button("Use Secret Key Again", key="use_secret_key_btn"):
            st.session_state.manual_key = ""
            st.rerun()
        st.markdown("[Get a free Groq key](https://console.groq.com)")

    with st.expander("AI settings", expanded=True):
        st.markdown("<div class='kicker g'>Model</div>", unsafe_allow_html=True)
        model_pick = seg_box("sidebar_model", ["120B", "20B"])
        st.session_state.model_name = "openai/gpt-oss-120b" if model_pick == "120B" else "openai/gpt-oss-20b"
        st.caption("120B = Most Powerful | 20B = Fast")
        style_opts = ["Simple Explain", "Story Mode", "Exam Mode", "Funny Mode"]
        st.session_state.mode = st.radio("Style", style_opts, index=style_opts.index(st.session_state.mode), key="sidebar_style_select")
        st.session_state.detail = st.radio("Detail Level", [1, 2, 3, 4, 5], index=st.session_state.detail - 1, key="sidebar_detail_slider", format_func=lambda d: {1: "1 Line", 2: "Short", 3: "Detail", 4: "Deep", 5: "Chapter"}[d])
        lang_opts = ["Simple English", "English", "Hindi", "Marathi"]
        st.session_state.lang = st.radio("Language", lang_opts, index=lang_opts.index(st.session_state.lang) if st.session_state.lang in lang_opts else 0, key="sidebar_lang_select")
        temp_opts = [0.0, 0.3, 0.5, 0.7, 1.0]
        cur_t = min(temp_opts, key=lambda o: abs(o - st.session_state.temperature))
        st.session_state.temperature = st.radio("Creativity", temp_opts, index=temp_opts.index(cur_t), key="sidebar_temp_slider", format_func=lambda o: {0.0: "Exact", 0.3: "Calm", 0.5: "Balanced", 0.7: "Creative", 1.0: "Wild"}[o])
        try:
            st.session_state.voice_on = st.toggle("Auto Voice Answer On", value=st.session_state.voice_on, key="sidebar_voice_toggle")
        except AttributeError:
            st.session_state.voice_on = st.checkbox("Auto Voice Answer On", value=st.session_state.voice_on, key="sidebar_voice_toggle")

    with st.expander("Search history"):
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

    with st.expander("My daily goal"):
        st.markdown("<div class='kicker g'>" + _html.escape(str(st.session_state.goal)) + "</div>", unsafe_allow_html=True)
        daily_done = st.radio("Today Progress Percent", [0, 20, 40, 60, 80, 100], index=1, key="daily_slider_main", format_func=lambda v: str(v) + "%")
        st.markdown("<div class='bar'><i style='width:" + str(daily_done) + "%'></i></div>", unsafe_allow_html=True)

    with st.expander("Favourites"):
        if not st.session_state.favourites:
            st.caption("No favourites yet.")
        else:
            for i, f in enumerate(st.session_state.favourites[:3]):
                st.markdown("<div class='favchip'>" + str(i + 1) + ". " + _html.escape(f[:60]) + "...</div>", unsafe_allow_html=True)

    with st.expander("Memory chats"):
        st.caption(f"Saved: {len(st.session_state.chat_sessions)} | Current: {len(st.session_state.chat)}")
        if st.button("New Chat", key="new_chat_btn_main", use_container_width=True, type="primary"):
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
nav_pick = seg_box("nav_sel", ["Chat", "Tools", "PDF", "Videos", "Marks"])
page_map = {"Chat": "Chat", "Tools": "Tools", "PDF": "PDF Chat", "Videos": "Videos", "Marks": "Marks"}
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
if st.session_state.current_page == "Chat":
    banner("voice", "Chat", "Ask anything", "Type or speak. The answer lands on the board.")
    section("Trending questions", "Tap one, then press Ask.")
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
    trend_pick = st.radio("Pick a trending question", trending, key="trending_select_main", label_visibility="collapsed")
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
    with panel("composer"):
        try:
            row = st.container(key="composer_row")
        except TypeError:
            row = st.container()
        with row:
            c_in, c_mic = st.columns([8, 1], gap="small")
            with c_in:
                user_q = st.text_input("Message", key="main_chat_input_main", placeholder="Ask anything... e.g. Teach me Gen AI", label_visibility="collapsed", on_change=send_on_enter)
            with c_mic:
                audio = None
                try:
                    with st.popover("🎙"):
                        st.caption("Tap the mic, speak, then stop.")
                        audio = st.audio_input("Speak", key="mic_main_input_fixed", label_visibility="collapsed")
                except AttributeError:
                    audio = st.audio_input("Speak", key="mic_main_input_fixed", label_visibility="collapsed")
        if audio is not None:
            audio_bytes = audio.read()
            sig = hashlib.md5(audio_bytes).hexdigest() if audio_bytes else ""
            if audio_bytes and len(audio_bytes) > 100 and sig != st.session_state.get("last_audio_sig"):
                st.session_state.last_audio_sig = sig
                with thinking("Listening", "Turning your voice into text"):
                    voice_text = transcribe_voice(audio_bytes, GROQ_KEY)
                if voice_text:
                    set_pending(voice_text)
                else:
                    note("warn", "Voice not understood. Please speak again.")
        b_send, b_listen = st.columns(2, gap="small")
        with b_send:
            send_clicked = st.button("Send", key="send_chat_btn_main", type="primary", use_container_width=True)
        with b_listen:
            listen_clicked = st.button("Listen", key="speak_last_btn_main_top", use_container_width=True)
        if send_clicked:
            if user_q.strip():
                set_pending(user_q.strip())
            else:
                note("warn", "Please write something or speak first!")
        if listen_clicked:
            if st.session_state.last_answer:
                audio_bytes = speak_text_fast(st.session_state.last_answer)
                if audio_bytes:
                    autoplay_audio(audio_bytes)
                    note("ok", "Playing fast voice.")
            else:
                note("info", "First ask a question, then press Listen.")
    st.divider()
    show_chat()

# ============================================================
#  PAGE: TOOLS
# ============================================================
if st.session_state.current_page == "Tools":
    banner("gears", "Tools", "Your toolbox", "Pick a topic, then tap any tool.")
    with panel("topic"):
        topic = st.text_input("Topic - e.g. Python, Gen AI, LLM", placeholder="Type Python...", key="tool_topic_input_main", value=st.session_state.tool_topic)
    st.session_state.tool_topic = topic
    tp = topic.strip()
    tview = st.session_state.tool_view

    if tview is not None:
        if st.button("< Back to all tools", key="marksbtn_back"):
            st.session_state.tool_view = None
            st.rerun()

    # ---------------- HUB ----------------
    if tview is None:
        st.markdown(TOOLBTN_CSS, unsafe_allow_html=True)
        tq = st.text_input("Search tools", placeholder="Search tools... quiz, notes, resume", key="tool_search", label_visibility="collapsed")
        tcat = st.radio("Category", TOOL_CATS, horizontal=True, key="tool_cat", label_visibility="collapsed")
        items = [t for t in TOOLS if (tcat == "All" or t["cat"] == tcat) and (not tq.strip() or tq.lower().strip() in (t["title"] + " " + t["desc"] + " " + t["cat"]).lower())]
        st.caption(str(len(items)) + " tools")
        if not items:
            note("info", "No tool found. Try another word.")
        try:
            grid = st.container(key="toolgrid")
        except TypeError:
            grid = st.container()
        with grid:
            for r in range(0, len(items), 2):
                cols = st.columns(2, gap="small")
                for col, t in zip(cols, items[r:r + 2]):
                    with col:
                        st.markdown(tile_html(t), unsafe_allow_html=True)
                        if st.button("Open" if t.get("view") else "Run", key="tgb_" + t["tone"] + "_" + t["id"], use_container_width=True):
                            if t.get("view") == "marks":
                                st.session_state.current_page = "Marks"
                                st.session_state.nav_sel = "Marks"
                                st.rerun()
                            elif t.get("view"):
                                st.session_state.tool_view = t["view"]
                                st.rerun()
                            else:
                                set_pending(t["prompt"](tp))

    # ---------------- SMART QUIZ ----------------
    if tview == "quiz":
        section("Smart Quiz", "Answer here. Get scored. Earn XP.")
        qz = st.session_state.quiz
        if not qz:
            with panel("planner"):
                q_n = st.radio("Questions", [5, 10], horizontal=True, key="qz_n")
                q_d = st.radio("Difficulty", ["Easy", "Medium", "Hard"], index=1, horizontal=True, key="qz_d")
                if st.button("Generate quiz", key="qz_gen", type="primary", use_container_width=True):
                    t_use = tp or "Gen AI"
                    with thinking("Writing your quiz", "Making " + str(q_n) + " " + q_d.lower() + " questions"):
                        data, raw = llm_json(
                            f'Create {q_n} {q_d} multiple choice questions on "{t_use}" for a student. '
                            'Return ONLY a JSON array and nothing else. Each item must look like '
                            '{"q":"question text","options":["option 1","option 2","option 3","option 4"],"answer":0,"explain":"one short line why"} '
                            'where answer is the index 0 to 3 of the correct option. Do not put A) B) labels in options.')
                    qs = valid_quiz(data)
                    if len(qs) < 2:
                        note("err", "Could not make the quiz. " + (raw[:140] if raw and raw.startswith(("API", "Model", "Error")) else "Please try again."))
                    else:
                        st.session_state.quiz = {"id": int(time.time()), "topic": t_use, "qs": qs, "done": False, "start": time.time(), "chosen": [], "limit": 60 * len(qs)}
                        st.rerun()
        else:
            qs = qz["qs"]
            if not qz["done"]:
                left = max(0, int(qz["limit"] - (time.time() - qz["start"])))
                show_html(TIMER_HTML, 66, HEX=MODES[mode_key]["hex"], SECS=left, TOTAL=qz["limit"])
                st.caption("Topic: " + qz["topic"] + "  |  " + str(len(qs)) + " questions")
                try:
                    box = st.container(key="quizbox")
                except TypeError:
                    box = st.container()
                with box:
                    for i, q in enumerate(qs):
                        st.markdown("<div class='qcard' style='--k:" + PALETTE[i % len(PALETTE)] + "'><small>QUESTION " + str(i + 1) + "</small><b>" + _html.escape(q["q"]) + "</b></div>", unsafe_allow_html=True)
                        st.radio("Q" + str(i + 1), q["options"], index=None, key="qz_" + str(qz["id"]) + "_" + str(i), label_visibility="collapsed")
                if st.button("Submit answers", key="qz_submit", type="primary", use_container_width=True):
                    chosen = []
                    for i, q in enumerate(qs):
                        v = st.session_state.get("qz_" + str(qz["id"]) + "_" + str(i))
                        chosen.append(q["options"].index(v) if v in q["options"] else None)
                    score = sum(1 for i, q in enumerate(qs) if chosen[i] == q["answer"])
                    qz["chosen"], qz["done"], qz["score"], qz["secs"] = chosen, True, score, int(time.time() - qz["start"])
                    st.session_state.analytics["quizzes"] += 1
                    st.session_state.analytics["xp"] += score * 3 + (10 if score == len(qs) else 0)
                    st.rerun()
            else:
                score, total = qz["score"], len(qs)
                pct = round(score / total * 100)
                col = "#35d07f" if pct >= 80 else ("#ffb020" if pct >= 50 else "#ff3347")
                msg = "Perfect! Bonus XP earned." if pct == 100 else ("Great work. Keep it up." if pct >= 80 else ("Good try. Review the mistakes below." if pct >= 50 else "Do not worry. Read the answers and try again."))
                st.markdown("<div class='scorebox'>" + score_ring(pct, col) + "<div><b>" + str(score) + " / " + str(total) + " correct</b><span>" + msg + "<br>Time: " + str(qz["secs"] // 60) + "m " + str(qz["secs"] % 60) + "s  |  +" + str(score * 3 + (10 if pct == 100 else 0)) + " XP</span></div></div>", unsafe_allow_html=True)
                wrong = []
                for i, q in enumerate(qs):
                    ch = qz["chosen"][i]
                    ok = ch == q["answer"]
                    if not ok:
                        wrong.append(q["q"] + " (correct: " + q["options"][q["answer"]] + ")")
                    yours = "No answer" if ch is None else q["options"][ch]
                    st.markdown("<div class='qcard' style='--k:" + ("#35d07f" if ok else "#ff3347") + "'><small>" + ("CORRECT" if ok else "WRONG") + " - Q" + str(i + 1) + "</small><b>" + _html.escape(q["q"]) + "</b><div class='yr'>Your answer: " + _html.escape(yours) + "</div><div class='yr'>Correct answer: <b style='display:inline;color:#35d07f'>" + _html.escape(q["options"][q["answer"]]) + "</b></div>"
                                + ("<div class='ex'>" + _html.escape(q["explain"]) + "</div>" if q["explain"] else "") + "</div>", unsafe_allow_html=True)
                cA, cB = st.columns(2, gap="small")
                with cA:
                    if st.button("New quiz", key="marksbtn_newquiz", use_container_width=True):
                        st.session_state.quiz = None
                        st.rerun()
                with cB:
                    if wrong and st.button("Explain mistakes", key="marksbtn_explain", use_container_width=True):
                        set_pending("I answered these quiz questions wrong on " + qz["topic"] + ": " + " | ".join(wrong) + ". Explain each correct answer in simple English with a small example.")

    # ---------------- FLIP CARDS ----------------
    if tview == "flash":
        section("Flip Cards", "Tap a card to flip it.")
        cards = st.session_state.cards
        if not cards:
            with panel("planner"):
                f_n = st.radio("Cards", [6, 8, 12], index=1, horizontal=True, key="fc_n")
                if st.button("Make flip cards", key="fc_gen", type="primary", use_container_width=True):
                    t_use = tp or "Python"
                    with thinking("Making your cards", "Short question and answer pairs"):
                        data, raw = llm_json(
                            f'Create {f_n} flashcards on "{t_use}" for a student. Return ONLY a JSON array and nothing else. '
                            'Each item looks like {"q":"short question","a":"short clear answer under 25 words"}.')
                    cs = valid_cards(data)
                    if len(cs) < 2:
                        note("err", "Could not make cards. Please try again.")
                    else:
                        st.session_state.cards = {"topic": t_use, "cards": cs}
                        st.rerun()
        else:
            st.caption("Topic: " + cards["topic"])
            data_js = json.dumps(cards["cards"]).replace("</", "<\\/")
            show_html(FLASH_HTML, 430, DATA=data_js, HEX=MODES[mode_key]["hex"], RGB=MODES[mode_key]["rgb"])
            if st.button("Make new cards", key="marksbtn_newcards", use_container_width=True):
                st.session_state.cards = None
                st.rerun()

    # ---------------- FOCUS TIMER ----------------
    if tview == "focus":
        section("Focus Timer", "25 minutes of deep work. Then claim your XP.")
        show_html(FOCUS_HTML, 400, HEX=MODES[mode_key]["hex"], RGB=MODES[mode_key]["rgb"])
        st.caption("Sessions finished: " + str(st.session_state.focus_sessions))
        if st.button("I finished a session: claim +10 XP", key="marksbtn_claim", use_container_width=True):
            st.session_state.focus_sessions += 1
            st.session_state.analytics["xp"] += 10
            st.rerun()

    # ---------------- PLANNER ----------------
    if tview == "planner":
        section("Study planner", "Select days and hours, AI builds your plan.")
        with panel("planner"):
            day_opts = [3, 7, 14, 30]
            hour_opts = [1, 2, 3, 4]
            st.session_state.planner_days = st.radio("How many days?", day_opts, index=day_opts.index(st.session_state.planner_days) if st.session_state.planner_days in day_opts else 1, key="pl_days", horizontal=True)
            st.session_state.planner_hours = st.radio("Hours per day?", hour_opts, index=hour_opts.index(st.session_state.planner_hours) if st.session_state.planner_hours in hour_opts else 1, key="pl_hours", horizontal=True)
            planner_goal = st.text_input("Goal - e.g. Learn Python, Exam, Gen AI Job", placeholder="Write your goal...", key="planner_goal_input")
            if st.button("Make my study plan", key="space4_planner_btn", type="primary", use_container_width=True):
                g = planner_goal.strip() or tp or "Gen AI Engineer"
                set_pending(f"Make {st.session_state.planner_days}-day study plan for {g}. I can study {st.session_state.planner_hours} hours per day. Give daily tasks, revision, test, and motivation. Simple English.")

    # ---------------- YOUTUBE ----------------
    
    if tview == "youtube":
        section("YouTube notes", "Paste a link, get summary + quiz + notes.")
        with panel("planner"):
            yt_link = st.text_input("YouTube link", placeholder="https://youtube.com/watch?v=...", key="yt_link_input_main")
            if st.button("Summary + Quiz + Notes", key="space2_yt", type="primary", use_container_width=True):
                if not yt_link.strip():
                    note("warn", "Paste a YouTube link first!")
                else:
                    set_pending(f"Summarize this YouTube video: {yt_link}. Give 10 points summary, 5 MCQs and short notes. Simple English.")

if st.session_state.current_page == "PDF Chat":
    banner("scan", "PDF chat", "Read my PDF", "RAG bot is on. Answers come only from your file.")
    st.markdown(f"<div class='tip-box'><span>Current document <b>{_html.escape(str(st.session_state.doc_name))}</b></span></div>", unsafe_allow_html=True)
    st.markdown(card("Three steps", "1. Upload PDF &nbsp;&nbsp; 2. Build brain &nbsp;&nbsp; 3. Ask below", "r"), unsafe_allow_html=True)
    with panel("pdf"):
        uploaded = st.file_uploader("Upload PDF", type=["pdf"], key="pdf_uploader_main_fixed")
        if uploaded is not None:
            if st.button("Build Brain From PDF", key="build_brain_btn_main", type="primary"):
                with thinking("Building brain", "Reading every page of your PDF"):
                    try:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                            tmp.write(uploaded.read())
                            tmp_path = tmp.name
                        try:
                            docs = PyPDFLoader(tmp_path).load()
                        finally:
                            os.remove(tmp_path)
                        vs = build_brain_from_docs(docs)
                        if vs is not None:
                            st.session_state.vectorstore = vs
                            st.session_state.doc_name = uploaded.name
                            st.session_state.bot_mode = "RAG Bot (PDF)"
                            st.session_state.current_page = "PDF Chat"
                            note("ok", f"Brain ready! Now ask from the RAG bot below. Document: {uploaded.name}")
                        else:
                            st.session_state.doc_name = uploaded.name
                            note("ok", "PDF loaded! Ask below.")
                        st.rerun()
                    except Exception as e:
                        note("err", f"PDF error: {str(e)[:300]}")
    st.divider()
    section("Ask from your PDF", "Same page. Same brain.")
    rag_q = st.text_input("Ask question from PDF...", key="rag_q_input_main", placeholder="e.g. What is in this PDF? Summarize page 1")
    pdf_pick = seg_box("pdf_act", ["Ask", "Listen"])
    if pdf_pick == "Ask":
        if st.button("Ask From PDF", key="rag_ask_btn_main", type="primary"):
            if not rag_q.strip():
                note("warn", "Please write a question first!")
            elif st.session_state.vectorstore is None and st.session_state.doc_name == "No Document":
                note("warn", "Please upload a PDF first!")
            else:
                slot = st.empty()
                slot.markdown(pipe_html(1), unsafe_allow_html=True)
                time.sleep(0.35)
                slot.markdown(pipe_html(2), unsafe_allow_html=True)
                context, sources = "", []
                try:
                    if st.session_state.vectorstore is not None:
                        docs = st.session_state.vectorstore.similarity_search(rag_q, k=4)
                        context = "\n".join([d.page_content[:1500] for d in docs])
                        for d in docs:
                            pg = d.metadata.get("page") if isinstance(getattr(d, "metadata", None), dict) else None
                            sources.append({"page": (pg + 1) if isinstance(pg, int) else None, "text": d.page_content[:260].replace("\n", " ")})
                except Exception:
                    context, sources = "", []
                time.sleep(0.3)
                slot.markdown(pipe_html(3), unsafe_allow_html=True)
                st.session_state.pending_q = ""
                st.session_state.chat.append({"role": "user", "content": f"[PDF] {rag_q}"})
                ans = ask_ai(rag_q, bot_mode="RAG Bot", context=context)
                slot.markdown(pipe_html(4), unsafe_allow_html=True)
                time.sleep(0.4)
                slot.empty()
                st.session_state.chat.append({"role": "assistant", "content": ans, "sources": sources})
                st.session_state.last_answer = ans
                st.session_state.analytics["questions"] += 1
                st.session_state.analytics["xp"] += 5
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
PALETTE = ["#3d7bff", "#35d07f", "#ffb020", "#ff3347", "#a96bff", "#22d3ee", "#ff7ac6", "#c6f432", "#ff8a3d", "#7dd3fc"]

def grade_of(pct, pass_pct):
    if pct >= 90:
        return "A+", "#35d07f"
    if pct >= 80:
        return "A", "#35d07f"
    if pct >= 70:
        return "B", "#3d7bff"
    if pct >= 60:
        return "C", "#22d3ee"
    if pct >= pass_pct:
        return "D", "#ffb020"
    return "F", "#ff3347"

def clean_marks(df):
    rows = []
    for _, r in df.iterrows():
        name = str(r.get("Subject") or "").strip()
        if not name or name.lower() == "nan":
            continue
        try:
            got = float(r.get("Obtained"))
            mx = float(r.get("Max"))
        except (TypeError, ValueError):
            continue
        if math.isnan(got) or math.isnan(mx) or mx <= 0:
            continue
        got = max(0.0, min(got, mx))
        rows.append({"Subject": name, "Obtained": got, "Max": mx, "Percent": round(got / mx * 100, 1)})
    return pd.DataFrame(rows, columns=["Subject", "Obtained", "Max", "Percent"])

def analyse_marks(df, pass_pct):
    total = float(df["Obtained"].sum())
    max_total = float(df["Max"].sum())
    pct = round(total / max_total * 100, 1)
    grade, color = grade_of(pct, pass_pct)
    failed = df[df["Percent"] < pass_pct]["Subject"].tolist()
    best = df.loc[df["Percent"].idxmax()]
    worst = df.loc[df["Percent"].idxmin()]
    nxt = None
    for th, g in [(pass_pct, "D"), (60, "C"), (70, "B"), (80, "A"), (90, "A+")]:
        if th > pct:
            nxt = (g, max(1, math.ceil(th / 100 * max_total - total)))
            break
    return {"total": total, "max_total": max_total, "pct": pct, "grade": grade, "color": color,
            "failed": failed, "passed": not failed, "best": best, "worst": worst, "next": nxt}

def style_chart(ch, height=320):
    return (ch.properties(height=height, background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor="#cfd6cb", titleColor="#cfd6cb", gridColor="#1c1c1c", domainColor="#333333", tickColor="#333333", labelFontSize=12)
            .configure_legend(labelColor="#cfd6cb", titleColor="#cfd6cb", orient="bottom", labelFontSize=12))

def show_chart(ch):
    try:
        st.altair_chart(ch, use_container_width=True, theme=None)
    except TypeError:
        st.altair_chart(ch, use_container_width=True)

def pie_chart(df):
    base = alt.Chart(df).encode(
        theta=alt.Theta("Obtained:Q", stack=True),
        color=alt.Color("Subject:N", scale=alt.Scale(range=PALETTE), legend=alt.Legend(title=None)),
        tooltip=["Subject", "Obtained", "Max", "Percent"])
    arc = base.mark_arc(innerRadius=60, outerRadius=118, stroke="#000", strokeWidth=3)
    txt = base.mark_text(radius=140, size=12, fontWeight="bold").encode(text=alt.Text("Obtained:Q", format="g"), color=alt.value("#ffffff"))
    return style_chart(arc + txt, 330)

def lost_chart(total, max_total):
    d = pd.DataFrame({"Part": ["Scored", "Lost"], "Marks": [total, max(0.0, max_total - total)]})
    base = alt.Chart(d).encode(
        theta=alt.Theta("Marks:Q", stack=True),
        color=alt.Color("Part:N", scale=alt.Scale(domain=["Scored", "Lost"], range=["#35d07f", "#ff3347"]), legend=alt.Legend(title=None)),
        tooltip=["Part", "Marks"])
    arc = base.mark_arc(innerRadius=60, outerRadius=118, stroke="#000", strokeWidth=3)
    txt = base.mark_text(radius=140, size=12, fontWeight="bold").encode(text=alt.Text("Marks:Q", format="g"), color=alt.value("#ffffff"))
    return style_chart(arc + txt, 330)

def bar_chart(df, pass_pct):
    bars = alt.Chart(df).mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8).encode(
        x=alt.X("Subject:N", sort=None, axis=alt.Axis(labelAngle=-30, title=None)),
        y=alt.Y("Percent:Q", scale=alt.Scale(domain=[0, 100]), title="Percent"),
        color=alt.Color("Subject:N", scale=alt.Scale(range=PALETTE), legend=None),
        tooltip=["Subject", "Obtained", "Max", "Percent"])
    labels = bars.mark_text(dy=-8, fontSize=12, fontWeight="bold").encode(text=alt.Text("Percent:Q", format=".0f"), color=alt.value("#ffffff"))
    rule = alt.Chart(pd.DataFrame({"y": [pass_pct]})).mark_rule(color="#ffb020", strokeDash=[6, 4], size=2).encode(y="y:Q")
    return style_chart(bars + labels + rule, 330)

def trend_chart(hist):
    d = pd.DataFrame([{"Exam": h["exam"], "Percent": h["pct"], "Grade": h["grade"]} for h in hist])
    line = alt.Chart(d).mark_line(point=alt.OverlayMarkDef(size=110, filled=True), strokeWidth=3, color="#ffb020").encode(
        x=alt.X("Exam:N", sort=None, axis=alt.Axis(labelAngle=-20, title=None)),
        y=alt.Y("Percent:Q", scale=alt.Scale(domain=[0, 100])),
        tooltip=["Exam", "Percent", "Grade"])
    labels = line.mark_text(dy=-16, fontSize=12, fontWeight="bold").encode(text=alt.Text("Percent:Q", format=".0f"), color=alt.value("#ffffff"))
    return style_chart(line + labels, 300)

def save_exam(entry):
    hist = [h for h in st.session_state.exam_history if h["exam"] != entry["exam"]]
    hist.append(entry)
    st.session_state.exam_history = hist
    st.session_state.ma_msg = "Saved: " + entry["exam"]

def kpi(label, value, sub, color):
    return "<div class='kpi' style='--k:" + color + "'><small>" + label + "</small><b>" + value + "</b><em>" + sub + "</em></div>"

def ins(text, color):
    return "<div class='ins' style='--k:" + color + "'>" + text + "</div>"

if st.session_state.current_page == "Marks":
    banner("gears", "Marks", "Mark analyser", "Add your marks. See pie, bar and progress.")
    if st.session_state.get("ma_msg"):
        note("ok", st.session_state.pop("ma_msg"))
    with panel("marks"):
        ma_name = st.text_input("Student name", value=str(st.session_state.user or ""), key="ma_name")
        ma_exam = st.text_input("Exam name", value="Unit Test 1", key="ma_exam")
        pass_pct = st.number_input("Pass mark (%)", min_value=1, max_value=100, value=35, step=1, key="ma_pass")
        st.caption("Edit the table with your marks. Use the + row at the bottom to add a subject.")
        edited = st.data_editor(
            st.session_state.marks_df, num_rows="dynamic", use_container_width=True, hide_index=True,
            column_config={
                "Subject": st.column_config.TextColumn("Subject"),
                "Obtained": st.column_config.NumberColumn("Marks", min_value=0, step=1),
                "Max": st.column_config.NumberColumn("Out of", min_value=1, step=1),
            })
        st.session_state.marks_df = edited
    df = clean_marks(edited)
    if df.empty:
        note("warn", "Add at least one subject with marks to see the analysis.")
    else:
        a = analyse_marks(df, pass_pct)
        who = _html.escape(ma_name.strip() or "Student")
        st.markdown(
            "<div class='kpis'>"
            + kpi("Total", f"{a['total']:g} / {a['max_total']:g}", who, "#3d7bff")
            + kpi("Percentage", f"{a['pct']:.1f}%", _html.escape(ma_exam), "#35d07f")
            + kpi("Grade", a["grade"], "Pass mark " + str(int(pass_pct)) + "%", a["color"])
            + kpi("Result", "PASS" if a["passed"] else "FAIL", "All subjects clear" if a["passed"] else str(len(a["failed"])) + " subject(s) failed", "#35d07f" if a["passed"] else "#ff3347")
            + "</div>", unsafe_allow_html=True)

        section("Charts", "Pick a view.")
        view = st.radio("Chart", ["Pie", "Bar", "Scored vs lost", "Progress"], horizontal=True, key="ma_view", label_visibility="collapsed")
        if view == "Pie":
            show_chart(pie_chart(df))
        elif view == "Bar":
            show_chart(bar_chart(df, pass_pct))
        elif view == "Scored vs lost":
            show_chart(lost_chart(a["total"], a["max_total"]))
        else:
            if st.session_state.exam_history:
                show_chart(trend_chart(st.session_state.exam_history))
                if len(st.session_state.exam_history) < 2:
                    note("info", "Save one more exam to see your growth line.")
            else:
                note("info", "Press Save exam below. Saved exams appear here as a progress line.")

        section("Insights", "What your marks say.")
        best, worst = a["best"], a["worst"]
        html_ins = ins("Strongest: <b>" + _html.escape(str(best["Subject"])) + "</b> at " + f"{best['Percent']:g}%", "#35d07f")
        html_ins += ins("Needs work: <b>" + _html.escape(str(worst["Subject"])) + "</b> at " + f"{worst['Percent']:g}%", "#ff3347")
        if a["failed"]:
            html_ins += ins("Below pass mark: <b>" + _html.escape(", ".join(a["failed"])) + "</b>", "#ffb020")
        if a["next"]:
            html_ins += ins("Only <b>" + str(a["next"][1]) + "</b> more marks to reach grade <b>" + a["next"][0] + "</b>.", "#3d7bff")
        else:
            html_ins += ins("Top grade reached. Keep the habit going.", "#a96bff")
        st.markdown(html_ins, unsafe_allow_html=True)

        entry = {"exam": ma_exam.strip() or "Exam", "student": ma_name.strip(), "total": a["total"], "max": a["max_total"], "pct": a["pct"], "grade": a["grade"]}
        c1, c2 = st.columns(2, gap="small")
        with c1:
            st.button("Save exam", key="marksbtn_save", use_container_width=True, on_click=save_exam, args=(entry,))
        with c2:
            plan = st.button("AI plan", key="marksbtn_plan", use_container_width=True)
        st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"), file_name="marks.csv", mime="text/csv", key="marksbtn_csv", use_container_width=True)
        if plan:
            lines = "; ".join(f"{r.Subject}: {r.Obtained:g}/{r.Max:g}" for r in df.itertuples())
            set_pending(f"My marks in {entry['exam']}: {lines}. Total {a['total']:g}/{a['max_total']:g} ({a['pct']:.1f}%), grade {a['grade']}. Weakest subject: {worst['Subject']}. Tell my strong and weak subjects, then make a 7-day improvement plan with daily study hours. Simple English.")

    if st.session_state.exam_history:
        section("Saved exams", "Your history this session.")
        rows = "".join(
            "<tr><td>" + _html.escape(h["exam"]) + "</td><td>" + f"{h['total']:g}/{h['max']:g}" + "</td><td>" + f"{h['pct']:g}%" + "</td><td class='g'>" + h["grade"] + "</td></tr>"
            for h in st.session_state.exam_history)
        st.markdown("<table class='mtable'><tr><th>Exam</th><th>Marks</th><th>%</th><th>Grade</th></tr>" + rows + "</table>", unsafe_allow_html=True)
        if st.button("Clear saved exams", key="marksbtn_clear"):
            st.session_state.exam_history = []
            st.rerun()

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
        note("info", "No video found. Try another name.")
    for i, video in enumerate(filtered):
        tone = "r" if i % 2 == 0 else "b"
        st.markdown(card(video['title'], video['desc'] + "<br>Tag: " + video['tag'], tone), unsafe_allow_html=True)
        v_pick = seg_box(f"video_act_{i}", ["Load", "Summary", "Quiz"])
        if v_pick == "Load":
            if st.button("Load This Video", key=f"load_video_{i}"):
                st.session_state.selected_video = video["url"]
                st.video(video["url"])
                note("ok", "Video loaded!")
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
