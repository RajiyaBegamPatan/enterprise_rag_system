import os
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import ollama
import requests
import hashlib
import json

# ── PAGE CONFIG ──────────────────────────────
st.set_page_config(
    page_title="OfflineAI — Enterprise Knowledge System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ──────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg:      #0a0a0a;
    --bg2:     #111111;
    --bg3:     #181818;
    --bg4:     #1f1f1f;
    --bg5:     #262626;
    --gold:    #d4a017;
    --gold2:   #f0c040;
    --gold3:   #b8860b;
    --goldg:   rgba(212,160,23,0.18);
    --goldg2:  rgba(212,160,23,0.08);
    --goldg3:  rgba(212,160,23,0.04);
    --white:   #ffffff;
    --off:     #f5f0e8;
    --silver:  #c9b99a;
    --muted:   #7a6a50;
    --faint:   #3a3020;
    --border:  #2a2010;
    --bord2:   #3a3020;
    --green:   #22c55e;
    --red:     #ef4444;
    --font:    'Plus Jakarta Sans', sans-serif;
    --mono:    'JetBrains Mono', monospace;
}

*, *::before, *::after { box-sizing: border-box; }
html, body, .stApp, [class*="css"] {
    font-family: var(--font) !important;
    background-color: var(--bg) !important;
    color: var(--white) !important;
}
.stApp { background: var(--bg) !important; }
#MainMenu, footer, header, .stDeployButton,
[data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"] { display: none !important; }
.main .block-container { padding: 0 !important; max-width: 100% !important; }

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: var(--bg2) !important;
    border-right: 1px solid var(--border) !important;
    width: 290px !important;
}
section[data-testid="stSidebar"] .block-container { padding: 0 0 30px 0 !important; }
section[data-testid="stSidebar"] * { color: var(--white) !important; }

/* TEXT INPUTS */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: var(--bg3) !important;
    border: 1.5px solid var(--bord2) !important;
    border-radius: 12px !important;
    color: var(--white) !important;
    font-family: var(--font) !important;
    font-size: 0.94rem !important;
    padding: 12px 16px !important;
    transition: all 0.2s !important;
    caret-color: var(--gold) !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: var(--gold) !important;
    box-shadow: 0 0 0 3px var(--goldg) !important;
    background: var(--bg4) !important;
    outline: none !important;
}
.stTextInput > div > div > input::placeholder,
.stTextArea > div > div > textarea::placeholder { color: var(--muted) !important; }

/* CHAT INPUT */
[data-testid="stChatInput"] {
    background: #f5f0e8 !important;
    padding: 12px 32px 24px !important;
    border-top: 1px solid #d4c8a8 !important;
}
[data-testid="stChatInput"] > div {
    background: #ffffff !important;
    border: 1.5px solid #d4a017 !important;
    border-radius: 16px !important;
    transition: all 0.25s !important;
    padding: 4px 8px 4px 4px !important;
    max-width: 860px !important;
    margin: 0 auto !important;
    box-shadow: 0 2px 12px rgba(212,160,23,0.15) !important;
}
[data-testid="stChatInput"] > div:focus-within {
    border-color: var(--gold2) !important;
    box-shadow: 0 0 0 3px rgba(212,160,23,0.20), 0 4px 20px rgba(212,160,23,0.15) !important;
}
[data-testid="stChatInput"] textarea {
    background: transparent !important;
    border: none !important;
    color: #1a1a1a !important;
    font-family: var(--font) !important;
    font-size: 0.96rem !important;
    padding: 14px 12px !important;
    resize: none !important;
    box-shadow: none !important;
    outline: none !important;
    line-height: 1.5 !important;
    caret-color: #d4a017 !important;
}
[data-testid="stChatInput"] textarea::placeholder { color: #9a8a6a !important; }
[data-testid="stChatInput"] button {
    background: linear-gradient(135deg, var(--gold3), var(--gold)) !important;
    border: none !important;
    border-radius: 10px !important;
    color: #0a0a0a !important;
    width: 38px !important; height: 38px !important;
    margin: 4px !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 12px var(--goldg) !important;
}
[data-testid="stChatInput"] button:hover {
    transform: scale(1.08) !important;
    box-shadow: 0 6px 18px var(--goldg) !important;
}

.stChatInputContainer {
    background: #f5f0e8 !important;
    padding: 12px 32px 24px !important;
    border-top: 1px solid #d4c8a8 !important;
}
.stChatInputContainer > div {
    background: #ffffff !important;
    border: 1.5px solid #d4a017 !important;
    border-radius: 16px !important;
    padding: 4px 8px 4px 4px !important;
    max-width: 860px !important;
    margin: 0 auto !important;
    box-shadow: 0 2px 12px rgba(212,160,23,0.15) !important;
    transition: all 0.25s !important;
}
.stChatInputContainer > div:focus-within {
    border-color: var(--gold2) !important;
    box-shadow: 0 0 0 3px rgba(212,160,23,0.20) !important;
}
.stChatInputContainer textarea {
    background: transparent !important;
    border: none !important;
    color: #1a1a1a !important;
    font-family: var(--font) !important;
    font-size: 0.96rem !important;
    padding: 14px 12px !important;
    resize: none !important;
    box-shadow: none !important;
    outline: none !important;
    caret-color: #d4a017 !important;
}
.stChatInputContainer textarea::placeholder { color: #9a8a6a !important; }
.stChatInputContainer button {
    background: linear-gradient(135deg, var(--gold3), var(--gold)) !important;
    border: none !important; border-radius: 10px !important;
    color: #0a0a0a !important; width: 38px !important; height: 38px !important;
    margin: 4px !important; transition: all 0.2s !important;
    box-shadow: 0 4px 12px var(--goldg) !important;
}
.stChatInputContainer button:hover { transform: scale(1.08) !important; }

/* CHAT MESSAGES */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 6px 0 !important;
    max-width: 860px !important;
    margin: 0 auto !important;
    width: 100% !important;
}
[data-testid="stChatMessageContent"] {
    background: var(--bg3) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    padding: 18px 22px !important;
    font-size: 0.95rem !important;
    line-height: 1.8 !important;
    color: var(--off) !important;
    box-shadow: 0 2px 12px rgba(0,0,0,0.3) !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    background: var(--bg4) !important;
    border-color: var(--bord2) !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] {
    border-color: var(--gold3) !important;
    box-shadow: 0 0 0 1px var(--goldg3), 0 4px 20px rgba(0,0,0,0.3) !important;
}
[data-testid="stChatMessageAvatarAssistant"] {
    background: linear-gradient(135deg, var(--gold3), var(--gold)) !important;
    border-radius: 50% !important;
}

/* BUTTONS */
.stButton > button {
    background: linear-gradient(135deg, var(--gold3), var(--gold)) !important;
    color: #0a0a0a !important;
    font-family: var(--font) !important;
    font-weight: 700 !important;
    font-size: 0.875rem !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 10px 18px !important;
    letter-spacing: 0.01em !important;
    transition: all 0.2s !important;
    width: 100% !important;
    box-shadow: 0 4px 14px var(--goldg) !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, var(--gold), var(--gold2)) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px var(--goldg) !important;
}
.stButton > button:active { transform: none !important; }

/* FILE UPLOADER */
[data-testid="stFileUploader"] {
    background: var(--bg3) !important;
    border: 1.5px dashed var(--bord2) !important;
    border-radius: 16px !important;
    transition: all 0.25s !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--gold) !important;
    background: var(--goldg3) !important;
}
[data-testid="stFileUploaderDropzone"] {
    background: transparent !important;
    border: none !important;
    padding: 22px 16px !important;
    text-align: center !important;
}
[data-testid="stFileUploaderDropzone"] p { color: var(--silver) !important; font-size: 0.88rem !important; font-weight: 500 !important; }
[data-testid="stFileUploaderDropzone"] small { color: var(--muted) !important; font-size: 0.75rem !important; }
[data-testid="stFileUploaderDropzone"] svg { color: var(--gold) !important; width: 30px !important; height: 30px !important; }
[data-testid="stFileUploaderDropzone"] button {
    background: linear-gradient(135deg, var(--gold3), var(--gold)) !important;
    border: none !important;
    color: #0a0a0a !important;
    border-radius: 25px !important;
    font-family: var(--font) !important;
    font-weight: 700 !important;
    font-size: 0.82rem !important;
    padding: 8px 24px !important;
    transition: all 0.2s !important;
    width: auto !important;
    box-shadow: 0 4px 14px var(--goldg) !important;
    cursor: pointer !important;
}
[data-testid="stFileUploaderDropzone"] button:hover {
    background: linear-gradient(135deg, var(--gold), var(--gold2)) !important;
    transform: translateY(-1px) !important;
}
[data-testid="stFileUploaderFile"] {
    background: var(--bg4) !important;
    border: 1px solid var(--bord2) !important;
    border-radius: 10px !important;
    padding: 7px 14px !important;
    margin-top: 8px !important;
    font-size: 0.8rem !important;
    color: var(--silver) !important;
}

/* MULTISELECT */
.stMultiSelect > div > div {
    background: var(--bg3) !important;
    border: 1.5px solid var(--bord2) !important;
    border-radius: 12px !important;
    color: var(--white) !important;
}
.stMultiSelect span[data-baseweb="tag"] {
    background: var(--goldg) !important;
    border: 1px solid var(--gold) !important;
    border-radius: 6px !important;
    color: var(--gold2) !important;
    font-size: 0.76rem !important;
}

/* EXPANDER */
.streamlit-expanderHeader {
    background: var(--bg3) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--muted) !important;
    font-size: 0.8rem !important;
    font-family: var(--font) !important;
    padding: 8px 14px !important;
}
.streamlit-expanderContent {
    background: var(--bg2) !important;
    border: 1px solid var(--border) !important;
    border-top: none !important;
    border-radius: 0 0 10px 10px !important;
}

hr { border-color: var(--border) !important; margin: 12px 0 !important; }
.stSuccess { background: #031a10 !important; border-color: var(--green) !important; border-radius: 10px !important; color: #6ee7b7 !important; }
.stError   { background: #1a0808 !important; border-color: var(--red) !important; border-radius: 10px !important; color: #fda4af !important; }
.stInfo    { background: var(--bg3) !important; border-color: var(--gold) !important; border-radius: 10px !important; color: var(--gold2) !important; }
.stWarning { background: #1a1000 !important; border-color: var(--gold3) !important; border-radius: 10px !important; }
.stSpinner > div { border-color: var(--gold) transparent transparent !important; }

::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--bord2); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: var(--gold); }

/* AUTH PAGES */
.auth-card {
    background: var(--bg2);
    border: 1px solid var(--bord2);
    border-radius: 24px;
    padding: 48px 44px 40px;
    width: 440px;
    box-shadow: 0 40px 80px rgba(0,0,0,0.6), inset 0 1px 0 rgba(212,160,23,0.08);
}
.auth-logo { display: flex; align-items: center; justify-content: center; gap: 12px; margin-bottom: 6px; }
.auth-logo-icon { width: 50px; height: 50px; background: linear-gradient(135deg, var(--gold3), var(--gold)); border-radius: 14px; display: flex; align-items: center; justify-content: center; font-size: 1.5rem; box-shadow: 0 8px 24px var(--goldg); }
.auth-logo-name { font-size: 1.6rem; font-weight: 800; color: var(--white); letter-spacing: -0.03em; }
.auth-logo-name span { color: var(--gold); }
.auth-tagline { text-align: center; color: var(--muted); font-size: 0.82rem; margin-bottom: 32px; line-height: 1.5; }
.auth-label { font-size: 0.75rem; font-weight: 700; color: var(--silver); margin-bottom: 6px; letter-spacing: 0.06em; text-transform: uppercase; display: block; }
.auth-divider { display: flex; align-items: center; gap: 14px; margin: 20px 0; }
.auth-divider-line { flex: 1; height: 1px; background: var(--border); }
.auth-divider-txt { font-size: 0.73rem; color: var(--faint); font-weight: 500; }
.auth-footer { display: flex; align-items: center; justify-content: center; gap: 6px; margin-top: 24px; font-size: 0.71rem; color: var(--faint); text-align: center; line-height: 1.6; }

/* SIDEBAR COMPONENTS */
.sb-brand { display: flex; align-items: center; gap: 11px; padding: 24px 20px 16px; border-bottom: 1px solid var(--border); }
.sb-icon { width: 38px; height: 38px; background: linear-gradient(135deg, var(--gold3), var(--gold)); border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.1rem; box-shadow: 0 4px 16px var(--goldg); flex-shrink: 0; }
.sb-title { font-size: 1rem; font-weight: 800; color: var(--white); letter-spacing: -0.02em; line-height: 1.1; }
.sb-subtitle { font-size: 0.6rem; color: var(--muted); font-weight: 500; letter-spacing: 0.07em; text-transform: uppercase; margin-top: 2px; }
.sb-user { margin: 12px 14px; background: var(--bg3); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; display: flex; align-items: center; gap: 11px; }
.sb-avatar { width: 36px; height: 36px; background: linear-gradient(135deg, var(--gold3), #a07010); border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 0.82rem; font-weight: 700; color: #0a0a0a; flex-shrink: 0; box-shadow: 0 3px 10px var(--goldg); }
.sb-uname { font-size: 0.88rem; font-weight: 600; color: var(--white); }
.sb-urole  { font-size: 0.68rem; color: var(--gold); font-weight: 500; text-transform: uppercase; letter-spacing: 0.05em; }
.offline-badge { display: inline-flex; align-items: center; gap: 5px; background: rgba(34,197,94,0.1); border: 1px solid rgba(34,197,94,0.35); color: #86efac; border-radius: 20px; padding: 3px 10px; font-size: 0.68rem; font-weight: 600; }
.sb-stats { display: flex; gap: 8px; padding: 4px 14px 12px; }
.sb-stat { flex: 1; background: var(--bg3); border: 1px solid var(--border); border-radius: 10px; padding: 10px 8px; text-align: center; }
.sb-stat-n { font-size: 1.3rem; font-weight: 800; color: var(--gold); line-height: 1; }
.sb-stat-l { font-size: 0.6rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.07em; margin-top: 3px; }
.sb-sec { font-size: 0.67rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: var(--faint); padding: 14px 18px 7px; }
.doc-chip { display: inline-flex; align-items: center; gap: 5px; background: var(--goldg2); border: 1px solid var(--gold3); color: var(--gold2); border-radius: 20px; padding: 3px 12px; font-size: 0.72rem; font-weight: 500; margin: 2px; }
.src-tag { display: inline-flex; align-items: center; gap: 4px; font-size: 0.69rem; color: var(--muted); background: var(--bg3); border: 1px solid var(--border); border-radius: 5px; padding: 2px 8px; margin: 3px 3px 0 0; font-family: var(--mono); }
.ctx-box { background: var(--bg); border-left: 3px solid var(--gold); border-radius: 0 9px 9px 0; padding: 14px 18px; font-family: var(--mono); font-size: 0.76rem; color: var(--muted); line-height: 1.75; }
.chat-hdr { padding: 20px 32px 14px; border-bottom: 1px solid var(--border); background: var(--bg); position: sticky; top: 0; z-index: 10; }
.chat-hdr-row { display: flex; align-items: center; gap: 10px; }
.chat-hdr-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
.chat-hdr-title { font-size: 1rem; font-weight: 700; color: var(--white); }
.chat-hdr-chips { margin-top: 8px; padding-left: 18px; }
.empty-wrap { display: flex; flex-direction: column; align-items: center; justify-content: center; min-height: 58vh; text-align: center; padding: 48px 32px; }
.empty-glyph { width: 72px; height: 72px; background: var(--bg3); border: 1px solid var(--border); border-radius: 20px; display: flex; align-items: center; justify-content: center; font-size: 2rem; margin-bottom: 22px; box-shadow: 0 8px 32px rgba(0,0,0,0.3); }
.empty-title { font-size: 1.35rem; font-weight: 700; color: var(--white); margin-bottom: 10px; }
.empty-sub { font-size: 0.9rem; color: var(--muted); max-width: 380px; line-height: 1.7; }
</style>
""", unsafe_allow_html=True)


# ── USER STORAGE ─────────────────────────────
USERS_FILE = "users.json"

def hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE) as f:
            return json.load(f)
    default = {
        "admin":    {"password": hash_pw("admin123"), "role": "Admin",    "name": "Admin"},
        "employee": {"password": hash_pw("emp123"),   "role": "Employee", "name": "Employee"},
    }
    save_users(default)
    return default

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)


# ── EMBEDDING MODEL ──────────────────────────
@st.cache_resource
def load_model():
    try:
        return SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    except Exception as e:
        st.error(f"❌ Model failed: {e}")
        return None

embed_model = load_model()
if embed_model is None:
    st.stop()


# ── SESSION STATE ────────────────────────────
for k, v in {
    "logged_in": False, "username": "", "role": "",
    "auth_page": "signin",
    "users": load_users(),
    "docs": {}, "active_docs": [], "chat_history": [],
}.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ════════════════════════════════════════════
#  AUTH PAGES
# ════════════════════════════════════════════
def auth_header(subtitle):
    st.markdown(f"""
    <div class='auth-logo'>
        <div class='auth-logo-icon'>🧠</div>
        <div class='auth-logo-name'>Offline<span>AI</span></div>
    </div>
    <div class='auth-tagline'>
        Enterprise Knowledge System<br>
        <span style='color:#7a6a50;font-size:0.78rem'>{subtitle}</span>
    </div>
    """, unsafe_allow_html=True)

def signin_page():
    st.markdown("<div style='height:30px'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 1.05, 1])
    with c2:
        st.markdown("<div class='auth-card'>", unsafe_allow_html=True)
        auth_header("Sign in to your account")
        st.markdown("<span class='auth-label'>Username</span>", unsafe_allow_html=True)
        username = st.text_input("", placeholder="Enter your username", key="si_user", label_visibility="collapsed")
        st.markdown("<span class='auth-label' style='margin-top:14px;display:block'>Password</span>", unsafe_allow_html=True)
        password = st.text_input("", placeholder="Enter your password", type="password", key="si_pass", label_visibility="collapsed")
        st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
        if st.button("Sign In →", key="signin_btn"):
            users = st.session_state.users
            if username in users and users[username]["password"] == hash_pw(password):
                st.session_state.logged_in = True
                st.session_state.username  = username
                st.session_state.role      = users[username]["role"]
                st.rerun()
            else:
                st.error("❌ Invalid username or password.")
        st.markdown("""
        <div class='auth-divider'>
            <div class='auth-divider-line'></div>
            <div class='auth-divider-txt'>OR</div>
            <div class='auth-divider-line'></div>
        </div>
        """, unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Create Account", key="go_signup"):
                st.session_state.auth_page = "signup"
                st.rerun()
        with col2:
            if st.button("Forgot Password", key="go_forgot"):
                st.session_state.auth_page = "forgot"
                st.rerun()
        st.markdown("<div class='auth-footer'>🔒 Fully offline · No data leaves your machine</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


def signup_page():
    st.markdown("<div style='height:30px'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 1.05, 1])
    with c2:
        st.markdown("<div class='auth-card'>", unsafe_allow_html=True)
        auth_header("Create your account")
        st.markdown("<span class='auth-label'>Full Name</span>", unsafe_allow_html=True)
        fullname = st.text_input("", placeholder="Enter your full name", key="su_name", label_visibility="collapsed")
        st.markdown("<span class='auth-label' style='display:block;margin-top:12px'>Username</span>", unsafe_allow_html=True)
        username = st.text_input("", placeholder="Choose a username", key="su_user", label_visibility="collapsed")
        st.markdown("<span class='auth-label' style='display:block;margin-top:12px'>Password</span>", unsafe_allow_html=True)
        password = st.text_input("", placeholder="Create a password (min 6 chars)", type="password", key="su_pass", label_visibility="collapsed")
        st.markdown("<span class='auth-label' style='display:block;margin-top:12px'>Confirm Password</span>", unsafe_allow_html=True)
        confirm  = st.text_input("", placeholder="Confirm your password", type="password", key="su_conf", label_visibility="collapsed")
        st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
        if st.button("Create Account →", key="signup_btn"):
            users = st.session_state.users
            if not fullname or not username or not password:
                st.error("❌ All fields are required.")
            elif len(password) < 6:
                st.error("❌ Password must be at least 6 characters.")
            elif password != confirm:
                st.error("❌ Passwords do not match.")
            elif username in users:
                st.error("❌ Username already exists. Choose another.")
            else:
                users[username] = {"password": hash_pw(password), "role": "Employee", "name": fullname}
                save_users(users)
                st.session_state.users = users
                st.success(f"✅ Account created! Welcome, {fullname}. Please sign in.")
                import time; time.sleep(1.5)
                st.session_state.auth_page = "signin"
                st.rerun()
        st.markdown("""
        <div class='auth-divider'>
            <div class='auth-divider-line'></div>
            <div class='auth-divider-txt'>Already have an account?</div>
            <div class='auth-divider-line'></div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("← Back to Sign In", key="back_signin1"):
            st.session_state.auth_page = "signin"
            st.rerun()
        st.markdown("<div class='auth-footer'>🔒 Fully offline · No data leaves your machine</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


def forgot_page():
    st.markdown("<div style='height:30px'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 1.05, 1])
    with c2:
        st.markdown("<div class='auth-card'>", unsafe_allow_html=True)
        auth_header("Reset your password")
        st.markdown("<span class='auth-label'>Username</span>", unsafe_allow_html=True)
        username = st.text_input("", placeholder="Enter your username", key="fp_user", label_visibility="collapsed")
        st.markdown("<span class='auth-label' style='display:block;margin-top:12px'>New Password</span>", unsafe_allow_html=True)
        new_pass = st.text_input("", placeholder="Enter new password (min 6 chars)", type="password", key="fp_new", label_visibility="collapsed")
        st.markdown("<span class='auth-label' style='display:block;margin-top:12px'>Confirm New Password</span>", unsafe_allow_html=True)
        confirm  = st.text_input("", placeholder="Confirm new password", type="password", key="fp_conf", label_visibility="collapsed")
        st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
        if st.button("Reset Password →", key="reset_btn"):
            users = st.session_state.users
            if not username or not new_pass:
                st.error("❌ All fields are required.")
            elif username not in users:
                st.error("❌ Username not found.")
            elif len(new_pass) < 6:
                st.error("❌ Password must be at least 6 characters.")
            elif new_pass != confirm:
                st.error("❌ Passwords do not match.")
            else:
                users[username]["password"] = hash_pw(new_pass)
                save_users(users)
                st.session_state.users = users
                st.success("✅ Password reset! Please sign in.")
                import time; time.sleep(1.5)
                st.session_state.auth_page = "signin"
                st.rerun()
        st.markdown("""
        <div class='auth-divider'>
            <div class='auth-divider-line'></div>
            <div class='auth-divider-txt'>Remembered your password?</div>
            <div class='auth-divider-line'></div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("← Back to Sign In", key="back_signin2"):
            st.session_state.auth_page = "signin"
            st.rerun()
        st.markdown("<div class='auth-footer'>🔒 Fully offline · No data leaves your machine</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ── ROUTE AUTH ──
if not st.session_state.logged_in:
    page = st.session_state.auth_page
    if page == "signin":   signin_page()
    elif page == "signup": signup_page()
    elif page == "forgot": forgot_page()
    st.stop()


# ════════════════════════════════════════════
#  RAG ENGINE
# ════════════════════════════════════════════
def extract_text(file):
    reader = PdfReader(file)
    return "\n\n".join(p.extract_text().strip() for p in reader.pages if p.extract_text())

def make_chunks(text, size=600, overlap=100):
    chunks, i = [], 0
    while i < len(text):
        c = text[i:i+size].strip()
        if len(c) > 50:
            chunks.append(c)
        i += size - overlap
    return chunks

def build_index(chunks):
    emb = embed_model.encode(chunks, show_progress_bar=False).astype(np.float32)
    faiss.normalize_L2(emb)
    idx = faiss.IndexFlatIP(emb.shape[1])
    idx.add(emb)
    return idx

def retrieve(question, chunks, index, k=7):
    q = embed_model.encode([question]).astype(np.float32)
    faiss.normalize_L2(q)
    scores, ids = index.search(q, k)
    return [(chunks[i], float(scores[0][j])) for j, i in enumerate(ids[0]) if i < len(chunks)]

def check_relevance(question, chunks, index, threshold=0.20):
    q = embed_model.encode([question]).astype(np.float32)
    faiss.normalize_L2(q)
    scores, _ = index.search(q, 3)
    best = float(scores[0][0]) if len(scores[0]) > 0 else 0.0
    return best >= threshold
def get_answer(question, context):
    prompt = f"""Use ONLY the information in the document below.

DOCUMENT:
{context}

QUESTION:
{question}

If the document does not contain the answer, reply exactly:
This information is not available in the uploaded documents.

Otherwise, give only the answer. Do not repeat the instructions.
"""
    try:
        response = ollama.chat(
            model="llama3.2:3b",
          messages=[
    {
        "role": "system",
        "content": "Answer the user's question using only the provided document context. If the answer is not in the context, say exactly: This information is not available in the uploaded documents."
    },
    {
        "role": "user",
        "content": prompt
    }
],

            options={
                "temperature": 0.0,
                "num_predict": 150
            }
        )

        answer = response["message"]["content"].strip()

        if not answer:
            return "This information is not available in the uploaded documents."

        return answer

    except Exception as e:
        return f"⚠️ Ollama error: {e}"
# ════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class='sb-brand'>
        <div class='sb-icon'>🧠</div>
        <div>
            <div class='sb-title'>OfflineAI</div>
            <div class='sb-subtitle'>Enterprise Knowledge System</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    ini   = st.session_state.username[:2].upper()
    uname = st.session_state.users.get(st.session_state.username, {}).get("name", st.session_state.username.title())
    st.markdown(f"""
    <div class='sb-user'>
        <div class='sb-avatar'>{ini}</div>
        <div style='flex:1;min-width:0'>
            <div class='sb-uname'>{uname}</div>
            <div class='sb-urole'>{st.session_state.role}</div>
        </div>
        <div class='offline-badge'>🟢 Offline</div>
    </div>
    """, unsafe_allow_html=True)

    total_chunks = sum(
        len(st.session_state.docs[d]["chunks"])
        for d in st.session_state.active_docs if d in st.session_state.docs
    )
    st.markdown(f"""
    <div class='sb-stats'>
        <div class='sb-stat'><div class='sb-stat-n'>{len(st.session_state.docs)}</div><div class='sb-stat-l'>Docs</div></div>
        <div class='sb-stat'><div class='sb-stat-n'>{total_chunks}</div><div class='sb-stat-l'>Chunks</div></div>
        <div class='sb-stat'><div class='sb-stat-n'>{len(st.session_state.chat_history)}</div><div class='sb-stat-l'>Chats</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("<div class='sb-sec'>📂 Upload Documents / PDFs</div>", unsafe_allow_html=True)
    files = st.file_uploader("upload", type="pdf", accept_multiple_files=True, label_visibility="collapsed")

    if files:
        if st.button("⚙️  Process & Index Documents"):
            for f in files:
                with st.spinner(f"Processing {f.name}..."):
                    try:
                        text = extract_text(f)
                        if not text.strip():
                            st.warning(f"⚠️ {f.name}: No text found.")
                            continue
                        chunks = make_chunks(text)
                        idx    = build_index(chunks)
                        st.session_state.docs[f.name] = {"chunks": chunks, "index": idx}
                        if f.name not in st.session_state.active_docs:
                            st.session_state.active_docs.append(f.name)
                        st.success(f"✅ {f.name} — {len(chunks)} chunks")
                    except Exception as e:
                        st.error(f"❌ {f.name}: {e}")
            st.session_state.chat_history = []
            st.rerun()

    if st.session_state.docs:
        st.markdown("<div class='sb-sec'>🗂 Select Documents</div>", unsafe_allow_html=True)
        st.session_state.active_docs = st.multiselect(
            "docs",
            options=list(st.session_state.docs.keys()),
            default=[d for d in st.session_state.active_docs if d in st.session_state.docs],
            label_visibility="collapsed",
        )
        c1, c2 = st.columns(2)
        with c1:
            if st.button("🗑 Clear Chat"):
                st.session_state.chat_history = []
                st.rerun()
        with c2:
            if st.button("✕ Clear Docs"):
                st.session_state.docs = {}
                st.session_state.active_docs = []
                st.session_state.chat_history = []
                st.rerun()

    st.divider()
    if st.button("⏻  Sign Out"):
        st.session_state.clear()
        st.rerun()

    st.markdown("<div style='padding:16px 18px 0;font-size:0.7rem;color:#3a3020;text-align:center;line-height:1.8'>🔒 All AI processing is local<br>No data leaves your machine</div>", unsafe_allow_html=True)


# ════════════════════════════════════════════
#  MAIN CHAT
# ════════════════════════════════════════════
if st.session_state.active_docs:
    chips = "".join(f"<span class='doc-chip'>📄 {d}</span>" for d in st.session_state.active_docs)
    st.markdown(f"""
    <div class='chat-hdr'>
        <div class='chat-hdr-row'>
            <div class='chat-hdr-dot' style='background:var(--green);box-shadow:0 0 6px var(--green)'></div>
            <div class='chat-hdr-title'>Enterprise Knowledge Chat</div>
        </div>
        <div class='chat-hdr-chips'>{chips}</div>
    </div>""", unsafe_allow_html=True)
else:
    st.markdown("""
    <div class='chat-hdr'>
        <div class='chat-hdr-row'>
            <div class='chat-hdr-dot' style='background:var(--red);box-shadow:0 0 6px var(--red)'></div>
            <div class='chat-hdr-title'>Enterprise Knowledge Chat</div>
        </div>
    </div>""", unsafe_allow_html=True)

if not st.session_state.docs:
    st.markdown("""
    <div class='empty-wrap'>
        <div class='empty-glyph'>📂</div>
        <div class='empty-title'>Upload your documents</div>
        <div class='empty-sub'>Add company PDFs from the sidebar — HR policies, IT manuals, reports — and start asking intelligent questions instantly.</div>
    </div>""", unsafe_allow_html=True)
    st.stop()

if not st.session_state.active_docs:
    st.markdown("""
    <div class='empty-wrap'>
        <div class='empty-glyph'>🗂️</div>
        <div class='empty-title'>Select documents to query</div>
        <div class='empty-sub'>Choose one or more documents from the sidebar to begin searching.</div>
    </div>""", unsafe_allow_html=True)
    st.stop()

if not st.session_state.chat_history:
    st.markdown("""
    <div class='empty-wrap'>
        <div class='empty-glyph'>🧠</div>
        <div class='empty-title'>Ready to answer your questions</div>
        <div class='empty-sub'>Ask anything about your uploaded documents. If the answer is not in the documents, I will clearly tell you so.</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<div style='max-width:860px;margin:0 auto;padding:16px 32px 0'>", unsafe_allow_html=True)
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("context"):
            with st.expander("📄 View source context"):
                st.markdown(f"<div class='ctx-box'>{msg['context'][:1200]}</div>", unsafe_allow_html=True)
            if msg.get("sources"):
                tags = "".join(f"<span class='src-tag'>📄 {s}</span>" for s in msg["sources"])
                st.markdown(f"<div style='margin-top:6px'>{tags}</div>", unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

question = st.chat_input("Ask about your documents...")

if question:
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.chat_history.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            all_res, relevant_found = [], False
            for doc_name in st.session_state.active_docs:
                if doc_name not in st.session_state.docs:
                    continue
                doc = st.session_state.docs[doc_name]
                if check_relevance(question, doc["chunks"], doc["index"], threshold=0.30):
                    relevant_found = True
                    for chunk, score in retrieve(question, doc["chunks"], doc["index"], k=7):
                        all_res.append((chunk, score, doc_name))

            if not relevant_found:
                ans     = "⚠️ This information is not available in the uploaded documents. Please refer to the relevant team or an external source."
                context = ""
                sources = []
            else:
                all_res.sort(key=lambda x: x[1], reverse=True)
                top     = all_res[:10]
                context = "\n\n---\n\n".join(r[0] for r in top)
                sources = list(dict.fromkeys(r[2] for r in top))
                ans     = get_answer(question, context)

        st.markdown(ans)
        if context:
            with st.expander("📄 View source context"):
                st.markdown(f"<div class='ctx-box'>{context[:1200]}</div>", unsafe_allow_html=True)
        if sources:
            tags = "".join(f"<span class='src-tag'>📄 {s}</span>" for s in sources)
            st.markdown(f"<div style='margin-top:6px'>{tags}</div>", unsafe_allow_html=True)

    st.session_state.chat_history.append({
        "role": "assistant", "content": ans,
        "context": context, "sources": sources,
    })