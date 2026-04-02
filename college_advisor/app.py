import os
import streamlit as st
from src.chatbot_engine import chat, load_colleges, get_groq_client
from dotenv import load_dotenv

load_dotenv()

# Page Config
st.set_page_config(
    page_title="CollegeAdvisor AI (KollegeApply)",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] { font-family: 'Sora', sans-serif; }

    /* Main background */
    .stApp { background: linear-gradient(135deg, #0f0c29, #302b63, #24243e); min-height: 100vh; }

    /* Chat container */
    .chat-wrapper { max-width: 780px; margin: 0 auto; padding: 10px 0 120px 0; }

    /* User bubble */
    .user-bubble {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white; border-radius: 18px 18px 4px 18px;
        padding: 12px 18px; margin: 8px 0 8px 60px;
        box-shadow: 0 4px 15px rgba(102,126,234,0.4);
        font-size: 0.95rem; line-height: 1.6;
    }

    /* Assistant bubble */
    .bot-bubble {
        background: rgba(255,255,255,0.07);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.12);
        color: #e8e8f0; border-radius: 18px 18px 18px 4px;
        padding: 14px 20px; margin: 8px 60px 8px 0;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        font-size: 0.95rem; line-height: 1.7;
    }

    /* College card */
    .college-card {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(102,126,234,0.3);
        border-radius: 12px; padding: 14px 18px; margin: 8px 0;
        transition: all 0.2s ease;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(15,12,41,0.95) !important;
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    section[data-testid="stSidebar"] * { color: #c8c8e8 !important; }

    /* Input area */
    .stTextInput input, .stChatInput textarea {
        background: rgba(255,255,255,0.08) !important;
        color: white !important;
        border: 1px solid rgba(102,126,234,0.5) !important;
        border-radius: 12px !important;
        font-family: 'Sora', sans-serif !important;
    }

    /* Buttons */
    .stButton button {
        background: linear-gradient(135deg, #667eea, #764ba2) !important;
        color: white !important; border: none !important;
        border-radius: 10px !important;
        font-family: 'Sora', sans-serif !important;
        font-weight: 600 !important;
    }

    /* Metrics */
    [data-testid="metric-container"] {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 10px; padding: 10px;
    }
    [data-testid="metric-container"] * { color: #e0e0f0 !important; }

    /* Expander */
    .streamlit-expanderHeader { color: #a0a0d0 !important; }

    /* Hide Streamlit branding */
    #MainMenu, footer { visibility: hidden; }
    header[data-testid="stHeader"] { background: transparent !important; }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: rgba(255,255,255,0.03); }
    ::-webkit-scrollbar-thumb { background: rgba(102,126,234,0.4); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# Session State Initialization

if "conversation"       not in st.session_state: st.session_state.conversation       = []
if "matched_colleges"   not in st.session_state: st.session_state.matched_colleges   = {}
if "profile"            not in st.session_state: st.session_state.profile            = {}
if "college_df"         not in st.session_state: st.session_state.college_df         = load_colleges()
if "client_ready"       not in st.session_state: st.session_state.client_ready       = False
if "groq_client"        not in st.session_state: st.session_state.groq_client        = None

# AUTO-INIT FROM ENV
if not st.session_state.client_ready:
    env_key = os.environ.get("GROQ_API_KEY")

    if env_key:
        try:
            st.session_state.groq_client = get_groq_client()
            st.session_state.client_ready = True
            st.session_state.using_env_key = True
        except Exception:
            st.session_state.client_ready = False

# Sidebar

with st.sidebar:
    st.markdown("## 🎓 CollegeAdvisor AI (KollegeApply)")
    st.markdown("*Your personal college counselor*")
    st.divider()

    # API Key input
    st.markdown("### ⚙️ Setup")
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Get your free key at console.groq.com"
    )
    if st.button("Connect", use_container_width=True):
        if api_key:
            os.environ["GROQ_API_KEY"] = api_key
            try:
                st.session_state.groq_client  = get_groq_client()
                st.session_state.client_ready = True
                st.success("✅ Connected to Groq!")
            except Exception as e:
                st.error(f"Connection failed: {e}")
        else:
            st.warning("Please enter your API key")

    st.divider()

    # Student Profile Display
    st.markdown("### 👤 Student Profile")
    profile = st.session_state.profile
    if profile:
        if profile.get("stream"):            st.metric("Stream",         profile["stream"])
        if profile.get("twelfth_percent"):   st.metric("12th %",         f"{profile['twelfth_percent']}%")
        if profile.get("entrance_exam"):     st.metric("Exam",           profile["entrance_exam"])
        if profile.get("entrance_score"):    st.metric("Score",          profile["entrance_score"])
        if profile.get("state_preference"):  st.metric("State Pref.",    profile["state_preference"])
        if profile.get("family_income_lpa"): st.metric("Family Income",  f"₹{profile['family_income_lpa']} LPA")
    else:
        st.caption("*Profile will update as you chat*")

    st.divider()

    # # Matched Colleges Quick View
    # if st.session_state.matched_colleges:
    #     st.markdown("### 🏛️ Matched Colleges")
    #     matched = st.session_state.matched_colleges
    #     if isinstance(matched, list):
    #         for i, col in enumerate(matched[:5], 1):
    #             st.markdown(f"**{i}.** {col.get('college_name', 'N/A')}")
    #             st.caption(f"📍 {col.get('city', '')}, {col.get('state', '')}")

    st.divider()

    # Reset button
    if st.button("🔄 New Session", use_container_width=True):
        st.session_state.conversation     = []
        st.session_state.matched_colleges = {}
        st.session_state.profile          = {}
        st.rerun()

    st.caption("Powered by Groq LLaMA 3.3 · 50 Indian Colleges")



# Main Chat Area

st.markdown("""
<div style='text-align:center; padding: 20px 0 10px 0;'>
  <h1 style='color:#fff; font-size:2.2rem; font-weight:700; letter-spacing:-1px; margin:0;'>
    🎓 College<span style='color:#667eea;'>Advisor</span> AI (KollegeApply)
  </h1>
  <p style='color:#9090b0; font-size:1rem; margin:6px 0 0 0;'>
    Find your perfect college · Powered by AI · 50 Top Indian Colleges
  </p>
</div>
""", unsafe_allow_html=True)

# Gate on API key
if not st.session_state.client_ready:
    st.markdown("""
    <div style='text-align:center; padding:60px 20px; color:#9090b0;'>
        <div style='font-size:3rem;'>🔑</div>
        <h3 style='color:#c0c0d8;'>Set up your API Key to begin</h3>
        <p>Enter your <strong style='color:#667eea;'>free Groq API key</strong> in the sidebar.<br>
        Get one instantly at <a href='https://console.groq.com' target='_blank' style='color:#667eea;'>console.groq.com</a></p>
        <p style='font-size:0.85rem; margin-top:20px;'>
        Or set the <code style='background:rgba(255,255,255,0.1);padding:2px 8px;border-radius:4px;'>GROQ_API_KEY</code> 
        environment variable before launching.
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# Welcome message on first load
if not st.session_state.conversation:
    st.markdown("""
    <div class='bot-bubble' style='max-width:680px; margin:20px auto;'>
        👋 <strong>Hello! I'm CollegeAdvisor AI (KollegeApply)</strong><br><br>
        I'll help you find the <strong>top 3–5 colleges</strong> that perfectly match your profile from our database of 50 premier Indian institutions.<br><br>
        To get started, could you tell me:
        <ol style='margin:10px 0 0 0; padding-left:20px;'>
          <li>Which stream are you interested in? <em>(Engineering / Medical / MBA / Law)</em></li>
          <li>What was your 12th standard percentage?</li>
          <li>Do you have an entrance exam score? <em>(JEE, NEET, CAT, etc.)</em></li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

# Render conversation history
for msg in st.session_state.conversation:
    if msg["role"] == "user":
        st.markdown(f'<div class="user-bubble">🧑‍🎓 {msg["content"]}</div>', unsafe_allow_html=True)
    else:
        # Render bot messages — handle markdown in content
        content = msg["content"].replace("\n", "<br>")
        st.markdown(f'<div class="bot-bubble">🤖 {content}</div>', unsafe_allow_html=True)

# Quick-start suggestion chips (only before first user message)

if not st.session_state.conversation:
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    suggestions = [
        ("⚙️ Engineering", "I want to study Engineering. My 12th percentage is 85% and I scored 120 in JEE Mains."),
        ("🩺 Medical",     "I'm interested in Medical / MBBS. I scored 580 in NEET with 88% in 12th."),
        ("💼 MBA",         "I want to pursue MBA after graduation. I scored 85 percentile in CAT."),
        ("⚖️ Law",         "I want to study Law (LLB). My 12th percentage is 80% and I appeared for CLAT."),
    ]
    for col, (label, prompt) in zip([col1, col2, col3, col4], suggestions):
        with col:
            if st.button(label, use_container_width=True, key=f"chip_{label}"):
                # Auto-send the suggestion
                with st.spinner("Thinking..."):
                    reply, updated_conv, meta = chat(
                        prompt,
                        st.session_state.conversation,
                        st.session_state.college_df,
                        st.session_state.groq_client
                    )
                st.session_state.conversation = updated_conv
                if meta.get("profile"):            st.session_state.profile          = meta["profile"]
                if meta.get("matched"):            st.session_state.matched_colleges = meta["matched"]
                st.rerun()


# Chat Input
st.markdown("<br>", unsafe_allow_html=True)
user_input = st.chat_input("Tell me about your academic background, stream, or ask about colleges...")

if user_input:
    with st.spinner("🤔 Analyzing your profile..."):
        try:
            reply, updated_conv, meta = chat(
                user_input,
                st.session_state.conversation,
                st.session_state.college_df,
                st.session_state.groq_client
            )
            st.session_state.conversation = updated_conv
            if meta.get("profile"):            st.session_state.profile          = meta["profile"]
            if meta.get("matched"):            st.session_state.matched_colleges = meta["matched"]
        except Exception as e:
            st.error(f"Error: {e}")
    st.rerun()