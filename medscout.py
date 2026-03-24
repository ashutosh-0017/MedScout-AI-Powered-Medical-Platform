import streamlit as st
import google.generativeai as genai
from PIL import Image
import tempfile
import os
import PyPDF2
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Page config
st.set_page_config(page_title="MedScout", page_icon="🩺", layout="wide")

# Styling - Premium Dark Medical Theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ── Global ── */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Soften the background completely and remove default gray boxes */
    .stApp {
        background: radial-gradient(circle at top right, #0f1c32 0%, #060913 100%) !important;
        color: #e8edf5;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #091221 0%, #050810 100%);
        border-right: 1px solid rgba(56, 139, 253, 0.1) !important;
    }
    [data-testid="stSidebar"] * {
        color: #cbd5e1 !important;
    }
    
    /* Hide the default radio circles completely */
    [data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label > div:first-child {
        display: none !important;
    }
    
    /* Make the label take the full width as a block button */
    [data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label {
        background: transparent;
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 12px 14px;
        margin: 4px 0;
        cursor: pointer;
        transition: all 0.2s ease;
        display: flex;
        font-weight: 500;
        width: 100%;
        align-items: center;
    }
    [data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:hover {
        background: rgba(56, 139, 253, 0.08);
        color: #ffffff !important;
    }
    
    /* Selected state */
    [data-testid="stSidebar"] [data-baseweb="radio"] [aria-checked="true"] + div,
    [data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label[data-checked="true"],
    [data-testid="stSidebar"] .stRadio [aria-checked="true"] {
        background: rgba(56, 139, 253, 0.15) !important;
        border-color: rgba(56, 139, 253, 0.3) !important;
        color: #ffffff !important;
        box-shadow: inset 0 0 12px rgba(56, 139, 253, 0.1);
    }

    /* ── Headings ── */
    h1 { color: #f8fafc !important; font-weight: 800; letter-spacing: -0.5px; }
    h2 { color: #f1f5f9 !important; font-weight: 700; letter-spacing: -0.3px; }
    h3 { color: #e2e8f0 !important; font-weight: 600; }
    p, li, span, label { color: #94a3b8 !important; }
    strong { color: #f8fafc !important; }

    /* ── Cards / Containers ── */
    .stContainer, [data-testid="stVerticalBlock"] > div > div {
        color: #f8fafc;
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.6rem 1.4rem !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
        letter-spacing: 0.3px !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 4px 14px 0 rgba(37, 99, 235, 0.39) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.5) !important;
        background: linear-gradient(135deg, #60a5fa 0%, #3b82f6 100%) !important;
    }
    .stButton > button:active { transform: translateY(0) !important; }

    /* ── Inputs (True dark glass) ── */
    div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="textarea"] {
        background-color: rgba(15, 23, 42, 0.6) !important;
        border: 1px solid rgba(148, 163, 184, 0.2) !important;
        border-radius: 10px !important;
        transition: all 0.2s ease !important;
    }
    div[data-baseweb="input"]:focus-within, div[data-baseweb="base-input"]:focus-within {
        border-color: #3b82f6 !important;
        background-color: rgba(15, 23, 42, 0.8) !important;
        box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.2) !important;
    }
    input, textarea {
        color: #f8fafc !important;
        font-size: 0.95rem !important;
        padding: 0.5rem 0.2rem !important;
    }
    input::placeholder, textarea::placeholder { color: #64748b !important; }

    /* ── File uploader ── */
    [data-testid="stFileUploader"] {
        background: rgba(30, 41, 59, 0.4);
        border: 2px dashed rgba(59, 130, 246, 0.4);
        border-radius: 14px;
        padding: 1.5rem;
        transition: all 0.2s ease;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: rgba(59, 130, 246, 0.8);
        background: rgba(30, 41, 59, 0.7);
    }

    /* ── Alerts / callouts ── */
    .stAlert {
        border-radius: 12px !important;
        border: none !important;
    }
    div[data-testid="stAlert"][kind="warning"] { background: rgba(245, 158, 11, 0.1) !important; border-left: 4px solid #f59e0b !important; color: #fbbf24 !important; }
    div[data-testid="stAlert"][kind="success"] { background: rgba(16, 185, 129, 0.1) !important; border-left: 4px solid #10b981 !important; color: #34d399 !important; }
    div[data-testid="stAlert"][kind="info"] { background: rgba(59, 130, 246, 0.1) !important; border-left: 4px solid #3b82f6 !important; color: #93c5fd !important; }
    div[data-testid="stAlert"][kind="error"] { background: rgba(239, 68, 68, 0.1) !important; border-left: 4px solid #ef4444 !important; color: #fca5a5 !important; }
    .stAlert p, .stAlert span, .stAlert div { color: inherit !important; font-weight: 500; }

    /* ── Chat messages ── */
    [data-testid="stChatMessage"] {
        background: rgba(30, 41, 59, 0.5) !important;
        border: 1px solid rgba(148, 163, 184, 0.1) !important;
        border-radius: 14px !important;
        padding: 1rem 1.2rem !important;
        margin: 0.5rem 0 !important;
        backdrop-filter: blur(10px);
    }
    [data-testid="stChatMessage"][data-testid*="user"] {
        background: rgba(59, 130, 246, 0.08) !important;
        border-color: rgba(59, 130, 246, 0.2) !important;
    }
    [data-testid="stChatMessage"] p { color: #e2e8f0 !important; font-size: 0.95rem; line-height: 1.6; }

    /* ── Chat input ── */
    [data-testid="stChatInputContainer"] {
        border-radius: 12px !important;
        background-color: #0f172a !important;
        border: 1px solid rgba(148, 163, 184, 0.2) !important;
    }
    [data-testid="stChatInputContainer"]:focus-within {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.2) !important;
    }

    /* ── Tabs (clean transparent look) ── */
    .stTabs [data-baseweb="tab-list"] {
        background-color: transparent !important;
        border: none !important;
        border-bottom: 2px solid rgba(148, 163, 184, 0.1) !important;
        gap: 1.5rem;
        padding-bottom: 0;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent !important;
        border: none !important;
        color: #64748b !important;
        font-weight: 600 !important;
        padding: 0.8rem 0.5rem !important;
    }
    .stTabs [aria-selected="true"] {
        color: #3b82f6 !important;
        border-bottom: 2px solid #3b82f6 !important;
    }

    /* ── Tables ── */
    table { width: 100%; border-collapse: separate; border-spacing: 0; }
    th {
        background: rgba(30, 41, 59, 0.6);
        color: #94a3b8 !important;
        padding: 12px 16px;
        font-weight: 600;
        text-align: left;
        border-bottom: 1px solid rgba(148, 163, 184, 0.2);
    }
    td {
        color: #cbd5e1 !important;
        padding: 12px 16px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.1);
    }
    tr:hover td { background: rgba(59, 130, 246, 0.05); }

    /* ── Dividers ── */
    hr { border-color: rgba(148, 163, 184, 0.1) !important; margin: 2rem 0 !important; }

    /* ── Footer ── */
    .medscout-footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background: linear-gradient(90deg, rgba(9,18,33,0.95) 0%, rgba(5,8,16,0.95) 100%);
        backdrop-filter: blur(12px);
        color: #64748b;
        text-align: center;
        padding: 12px 0;
        font-size: 0.8rem;
        border-top: 1px solid rgba(148, 163, 184, 0.1);
        z-index: 9999;
    }
    .medscout-footer span { color: #ef4444; }

    /* Hide ugly Streamlit defaults but keep toolbar for sidebar toggle */
    footer { visibility: hidden !important; }
    #MainMenu { display: none !important; }

    /* ── Login card specific ── */
    .login-wrapper {
        display: flex;
        justify-content: center;
        padding: 1rem;
    }
    .login-card {
        background: rgba(15, 23, 42, 0.4);
        border: 1px solid rgba(59, 130, 246, 0.2);
        border-radius: 20px;
        padding: 2.5rem 3rem;
        box-shadow: 0 20px 40px -10px rgba(0,0,0,0.5), inset 0 1px 0 rgba(255,255,255,0.05);
        backdrop-filter: blur(16px);
        width: 100%;
        max-width: 450px;
        margin: 0 auto;
    }
    
    /* ── Animation classes ── */
    .pulse-glow {
        animation: glow 3s infinite alternate;
    }
    @keyframes glow {
        0% { filter: drop-shadow(0 0 10px rgba(59, 130, 246, 0.3)); }
        100% { filter: drop-shadow(0 0 25px rgba(59, 130, 246, 0.7)); }
    }
</style>

<div class="medscout-footer">
    ⚕️ &nbsp; MedScout AI &nbsp;·&nbsp; AI health insights. Not a diagnosis. &nbsp;<span>♥</span>&nbsp; Consult a professional.
</div>
""", unsafe_allow_html=True)


# Initialize Session State
if 'authenticated' not in st.session_state:
    # Try to restore session from query params on refresh
    if 'user' in st.query_params:
        st.session_state['authenticated'] = True
        st.session_state['username'] = st.query_params['user']
    else:
        st.session_state['authenticated'] = False
        st.session_state['username'] = None

if 'chat_history' not in st.session_state:
    st.session_state['chat_history'] = []
# Consult AI chat messages (separate from report history)
if 'messages' not in st.session_state:
    st.session_state['messages'] = []
# Store latest report findings for contextual chat
if 'report_findings' not in st.session_state:
    st.session_state['report_findings'] = ""
# Dummy user DB for prototyping
if 'users' not in st.session_state:
    st.session_state['users'] = {'admin': 'password123'}

@st.cache_resource
def load_faiss_index():
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = FAISS.load_local("faiss_index", embeddings)
        return vectorstore
    except Exception as e:
        st.error(f"Could not load FAISS library index. Please ensure build_index.py has been run. Error: {e}")
        return None

def login():
    st.markdown("""
    <div style="text-align:center; padding: 2.5rem 0 1.5rem 0;">
        <div style="font-size:3.5rem; margin-bottom:0.5rem;">🩺</div>
        <h1 style="font-size:2.4rem; font-weight:800; background: linear-gradient(135deg,#388bfd,#7ab8ff); -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin:0;">MedScout</h1>
        <p style="color:#6a8ab0 !important; font-size:1rem; margin:0.4rem 0 0 0;">Your AI-powered medical intelligence platform</p>
    </div>
    """, unsafe_allow_html=True)

    with st.container():
        col1, col2, col3 = st.columns([1, 1.6, 1])
        with col2:
            # We use native Streamlit tabs and inputs instead of wrapping in HTML 
            # to prevent rendering artifacts.
            st.markdown("<br>", unsafe_allow_html=True)
            tab1, tab2 = st.tabs(["🔑  Login", "✨  Sign Up"])

            with tab1:
                st.markdown("<br>", unsafe_allow_html=True)
                username = st.text_input("Username", placeholder="Enter your username", key="login_user")
                password = st.text_input("Password", placeholder="Enter your password", type="password", key="login_pass")
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("Login →", use_container_width=True):
                    if username in st.session_state['users'] and st.session_state['users'][username] == password:
                        st.session_state['authenticated'] = True
                        st.session_state['username'] = username
                        # Save to query params so refresh doesn't log them out
                        st.query_params['user'] = username
                        st.rerun()
                    else:
                        st.error("❌ Invalid username or password")

            with tab2:
                st.markdown("<br>", unsafe_allow_html=True)
                new_username = st.text_input("New Username", placeholder="Choose a username", key="signup_user")
                new_password = st.text_input("New Password", placeholder="Choose a strong password", type="password", key="signup_pass")
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("Create Account →", use_container_width=True):
                    if new_username in st.session_state['users']:
                        st.error("❌ Username already exists")
                    elif len(new_username) < 3 or len(new_password) < 5:
                        st.error("⚠️ Username ≥ 3 chars and Password ≥ 5 chars")
                    else:
                        st.session_state['users'][new_username] = new_password
                        # Auto-login after sign up so refresh works
                        st.session_state['authenticated'] = True
                        st.session_state['username'] = new_username
                        st.query_params['user'] = new_username
                        st.rerun()

    st.markdown("""
    <div style="text-align:center; margin-top:3rem; color:#475569 !important; font-size:0.85rem;">
        Demo account: <strong style="color:#64748b !important;">admin</strong> / <strong style="color:#64748b !important;">password123</strong>
    </div>""", unsafe_allow_html=True)


def logout():
    st.session_state['authenticated'] = False
    st.session_state['username'] = None
    st.session_state['chat_history'] = []   # Wipe report history on logout
    st.session_state['messages'] = []        # Wipe chat messages on logout
    st.session_state['report_findings'] = "" # Wipe context on logout
    # Clear query params on logout
    st.query_params.clear()
    st.rerun()

def configure_gemini():
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
        genai.configure(api_key=api_key)
        os.environ["GOOGLE_API_KEY"] = api_key # Needed for LangChain
        return True
    except KeyError:
        st.error("GEMINI_API_KEY not found in .streamlit/secrets.toml. Please configure it.")
        return False
    except Exception as e:
        st.error(f"Error configuring Gemini: {e}")
        return False

def analyze_report_page():
    st.title("🩺 Analyze Medical Report")
    st.markdown("Upload a medical report (JPG, PNG, or PDF) to get a summary and expert insights from our medical library.")
    
    if not configure_gemini():
        return
        
    vectorstore = load_faiss_index()
    if not vectorstore:
        return

    # ── Patient-Friendly Mode Toggle ──────────────────────────────────────
    st.markdown("""
    <div style="background: linear-gradient(135deg, rgba(16,185,129,0.1), rgba(5,150,105,0.05));
                border: 1px solid rgba(16,185,129,0.3); border-radius: 12px;
                padding: 1rem 1.4rem; margin-bottom: 1.2rem;">
        <strong style="color:#34d399 !important;">🧑‍🤝‍🧑 Patient-Friendly Mode</strong><br>
        <span style="color:#94a3b8 !important; font-size:0.88rem;">
            When ON, the report is explained using simple everyday language and analogies — no medical jargon.
        </span>
    </div>
    """, unsafe_allow_html=True)
    patient_mode = st.toggle("Enable Patient-Friendly Mode", value=False, key="patient_mode_toggle")
    if patient_mode:
        st.info("✅ **Patient-Friendly Mode is ON.** Output will use simple language, analogies, and a glossary.")

    uploaded_file = st.file_uploader("Choose a file", type=['jpg', 'jpeg', 'png', 'pdf'])
    
    if uploaded_file is not None:
        file_type = uploaded_file.type
        st.write(f"File **{uploaded_file.name}** uploaded successfully.")
        
        if st.button("Analyze Report"):
                
            with st.spinner("Analyzing with MedScout AI..."):
                try:
                    # Model selection
                    model = genai.GenerativeModel('gemini-2.5-flash')
                    
                    # STAGE 1: Extract Findings
                    st.toast("Extracting findings from report...", icon="🔍")
                    extraction_prompt = "Extract the key medical findings, symptoms, and diagnoses from this report. Be concise."
                    
                    extracted_text = ""
                    if 'image' in file_type:
                        image = Image.open(uploaded_file)
                        st.image(image, caption='Uploaded Medical File', use_container_width=True)
                        response = model.generate_content([extraction_prompt, image])
                        extracted_text = response.text
                    elif 'pdf' in file_type:
                        pdf_reader = PyPDF2.PdfReader(uploaded_file)
                        text = ""
                        for page in pdf_reader.pages:
                            text += page.extract_text() + "\\n"
                            
                        if not text.strip():
                            st.info("Scanned PDF detected. Using Gemini File API to analyze the document.")
                            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                                tmp.write(uploaded_file.getvalue())
                                tmp_path = tmp.name
                            
                            uploaded_gemini_file = genai.upload_file(tmp_path, mime_type="application/pdf")
                            response = model.generate_content([extraction_prompt, uploaded_gemini_file])
                            extracted_text = response.text
                            os.remove(tmp_path)
                            genai.delete_file(uploaded_gemini_file.name)
                        else:
                            full_prompt = f"{extraction_prompt}\\n\\nReport Content:\\n{text}"
                            response = model.generate_content(full_prompt)
                            extracted_text = response.text
                    else:
                        st.error("Unsupported file type")
                        return

                    # STAGE 2: Retrieve from FAISS
                    st.toast("Searching medical library...", icon="📚")
                    docs = vectorstore.similarity_search(extracted_text, k=4)
                    context = "\\n\\n".join([d.page_content for d in docs])
                    
                    # STAGE 3: Generate Final Integrated Response
                    st.toast("Generating expert insights...", icon="💡")

                    if patient_mode:
                        final_prompt = f"""
You are a compassionate family doctor explaining a medical report to a patient who has NO medical background.
Here is relevant medical context from our library:
{context}

Your rules (FOLLOW EXACTLY):
1. Replace ALL clinical/Latin terms with everyday words (e.g., 'Hyperlipidemia' → 'high blood fats', 'Inflammation' → 'redness and swelling').
2. Use simple everyday analogies to explain how conditions work (e.g., 'Your heart is like a pump...').
3. Write at a 6th-grade reading level. Be warm, supportive, and reduce anxiety.
4. Do NOT use any medical jargon in the main explanation — save terms for the glossary only.
5. Structure your response EXACTLY as:

## 📝 What this means for you
- (bullet point for each key finding, in plain English with an analogy if helpful)

## 📖 Simple Glossary
| Medical Term | What it means in simple words |
|---|---|
| (term found in report) | (plain English meaning) |

Remember: your goal is to inform and comfort, not to alarm.
"""
                    else:
                        final_prompt = f"""
                    You are a helpful medical assistant. You have been provided with:
                    1. A medical report (attached, or text below).
                    2. Relevant medical context extracted from our library:
                    {context}
                    
                    Generate a clear, human-readable response with EXACTLY two sections:
                    
                    ### Report Summary
                    (Provide an explanation of what the uploaded report/image means in simple terms)
                    
                    ### Expert Insights (from Library)
                    (Provide precautions and treatments found SPECIFICALLY in the provided library context based on the report's findings)
                    
                    Remember to respect the disclaimer that you are an AI.
                    """

                    if 'image' in file_type:
                        final_response = model.generate_content([final_prompt, image])
                    elif 'pdf' in file_type:
                        if text.strip(): # We extracted text earlier
                            final_response = model.generate_content(f"{final_prompt}\\n\\nOriginal Report Text:\\n{text}")
                        else: # We used file API earlier, but we deleted the file. Need to upload again or just use extracted text. Let's use extracted text from stage 1 for simplicity of this prototype.
                            final_response = model.generate_content(f"{final_prompt}\\n\\nExtracted Report Findings:\\n{extracted_text}")
                            
                    summary = final_response.text
                    
                    # Save findings into session state so Consult AI can use them
                    st.session_state['report_findings'] = extracted_text
                    
                    # Save to report history
                    st.session_state['chat_history'].append({"role": "user", "content": f"Uploaded {uploaded_file.name}"})
                    st.session_state['chat_history'].append({"role": "assistant", "content": summary})
                    
                except Exception as e:
                    import traceback
                    st.error(f"Error during analysis: {str(e)}\\n{traceback.format_exc()}")
                    
    # Display report analysis history (volatile)
    if st.session_state['chat_history']:
        st.markdown("### Analysis History (Session Only)")
        for message in reversed(st.session_state['chat_history']):
            if message['role'] == 'user':
                st.info(f"📄 **User**: {message['content']}")
            else:
                st.success(f"🤖 **MedScout AI**: {message['content']}")

    if st.session_state['report_findings']:
        st.info("💡 **Tip**: Go to **Consult AI** to ask follow-up questions about this report!")

# Emergency keywords that trigger an immediate safety response
EMERGENCY_KEYWORDS = [
    "chest pain", "heart attack", "stroke", "can't breathe", "cannot breathe",
    "difficulty breathing", "unconscious", "overdose", "severe bleeding",
    "suicidal", "suicide", "seizure", "choking", "anaphylaxis", "allergic reaction",
    "severe headache", "paralysis", "loss of vision", "severe chest", "112", "emergency"
]

def is_emergency(text: str) -> bool:
    text_lower = text.lower()
    return any(kw in text_lower for kw in EMERGENCY_KEYWORDS)

def consult_ai_page():
    st.title("💬 Consult AI")

    # Safety disclaimer at top of every session
    st.warning(
        "⚠️ **Important Notice**: MedScout AI is for **informational purposes only** and does NOT "
        "constitute medical advice, diagnosis, or treatment. Always consult a qualified healthcare "
        "professional before making any medical decisions. In case of an emergency, **call emergency "
        "services (102) immediately**."
    )

    if not configure_gemini():
        return

    vectorstore = load_faiss_index()

    # Show context banner if a report has been analyzed
    if st.session_state['report_findings']:
        st.success("📋 **Report context loaded.** Your questions will be answered in context of your analyzed report.")

    # Clear chat button
    if st.session_state['messages']:
        if st.button("🗑️ Clear Chat History"):
            st.session_state['messages'] = []
            st.rerun()

    st.markdown("---")

    # Render existing chat messages
    for msg in st.session_state['messages']:
        with st.chat_message(msg['role']):
            st.markdown(msg['content'])

    # Chat input
    user_input = st.chat_input("Ask a medical question... (e.g. What are the symptoms of diabetes?)")

    if user_input:
        # Show user message immediately
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state['messages'].append({"role": "user", "content": user_input})

        # ── EMERGENCY GUARD ───────────────────────────────────────────────────
        if is_emergency(user_input):
            emergency_response = (
                "🚨 **EMERGENCY DETECTED** 🚨\n\n"
                "Based on your message, this may be a **medical emergency**.\n\n"
                "**Please take the following steps immediately:**\n"
                "1. **Call 102 (or your local emergency number) RIGHT NOW.**\n"
                "2. Do not wait for online advice in an emergency.\n"
                "3. Stay calm and provide your location to the dispatcher.\n\n"
                "---\n"
                "*MedScout AI cannot provide emergency medical assistance. Please seek help immediately.*"
            )
            with st.chat_message("assistant"):
                st.markdown(emergency_response)
            st.session_state['messages'].append({"role": "assistant", "content": emergency_response})
            return  # Do NOT call Gemini for emergencies

        # ── RAG + CONTEXTUAL MEMORY ───────────────────────────────────────────
        with st.chat_message("assistant"):
            with st.spinner("Searching medical library and thinking..."):
                try:
                    model = genai.GenerativeModel('gemini-2.5-flash')

                    # Retrieve relevant docs from FAISS
                    retrieved_docs = []
                    sources = []
                    if vectorstore:
                        retrieved_docs = vectorstore.similarity_search(user_input, k=4)
                        sources = list({
                            doc.metadata.get('source', 'Medical Library').split('\\')[-1].split('/')[-1]
                            for doc in retrieved_docs
                        })
                    library_context = "\n\n".join([d.page_content for d in retrieved_docs])

                    # Build conversation history string (last 8 messages for context window)
                    history_str = ""
                    recent_msgs = st.session_state['messages'][:-1]  # exclude the latest user msg
                    for m in recent_msgs[-8:]:
                        role = "User" if m['role'] == 'user' else "MedScout AI"
                        history_str += f"{role}: {m['content']}\n\n"

                    # Build the full prompt
                    report_context_section = ""
                    if st.session_state['report_findings']:
                        report_context_section = f"""
**Patient's Uploaded Report Findings:**
{st.session_state['report_findings']}
---
"""

                    library_section = ""
                    if library_context:
                        library_section = f"""
**Relevant Medical Library Context:**
{library_context}
---
"""

                    full_prompt = f"""You are MedScout AI, a knowledgeable but cautious medical information assistant.

Your rules:
1. Always remind users you are an AI and not a substitute for professional medical advice.
2. Base your answers primarily on the provided medical library context when relevant.
3. If the answer is supported by the library context, say so (cite book name).
4. Keep answers clear, structured, and easy for a non-medical person to understand.
5. Never diagnose. Provide information and recommend consulting a doctor.

{report_context_section}
{library_section}
**Conversation History:**
{history_str}
**User's Latest Question:** {user_input}

Provide a helpful, safe, and informative answer:"""

                    response = model.generate_content(full_prompt)
                    answer = response.text

                    # Append source citations if we have them
                    if sources:
                        citation = "\n\n---\n📚 *Sources from Medical Library: " + ", ".join(sources) + "*"
                        answer += citation

                    st.markdown(answer)
                    st.session_state['messages'].append({"role": "assistant", "content": answer})

                except Exception as e:
                    error_msg = f"Sorry, I encountered an error: {str(e)}"
                    st.error(error_msg)
                    st.session_state['messages'].append({"role": "assistant", "content": error_msg})

def main_app():
    # Sidebar Navigation
    with st.sidebar:
        st.title("🩺 MedScout")
        st.markdown(f"Welcome, **{st.session_state['username']}**!")
        selection = st.radio(
            "Navigation",
            ["🏠 Home", "📄 Analyze Report", "💬 Consult AI", "👨‍⚕️ Find Doctors"],
            key="main_nav"
        )
        st.markdown("---")
        # Show chat badge if messages exist
        if st.session_state['messages']:
            st.caption(f"💬 {len(st.session_state['messages'])} messages in session")
        if st.button("Logout"):
            logout()
            
    # Page Routing
    if selection == "🏠 Home":
        st.title("Welcome to MedScout 🩺")
        st.markdown("""
        MedScout is your personal AI-powered medical assistant platform backed by real medical literature.
        
        ### What you can do
        | Feature | Description |
        |---|---|
        | 📄 **Analyze Report** | Upload a medical image or PDF. Get a plain-English summary + expert insights from Oxford & Gale medical textbooks. |
        | 💬 **Consult AI** | Ask any medical question in a chat interface. The AI searches the medical library and remembers your conversation. |
        | 👨‍⚕️ **Find Doctors** | Find specialists near you *(coming soon)*. |

        > ⚠️ All AI responses are for informational purposes only. Always consult a licensed professional.
        
        *Your privacy is important. All history is stored only for this session and wiped clean on logout.*
        """)
        
    elif selection == "📄 Analyze Report":
        analyze_report_page()

    elif selection == "💬 Consult AI":
        consult_ai_page()
        
    elif selection == "👨‍⚕️ Find Doctors":
        st.markdown(
            "<div class='page-header'><h1>👨‍⚕️ Find Doctors</h1>"
            "<p>Find top specialists in your city powered by AI.</p></div>",
            unsafe_allow_html=True
        )

        col1, col2 = st.columns([1, 1])
        with col1:
            city_name = st.text_input("City Name", placeholder="e.g., Mumbai, Delhi, Patna")
        with col2:
            specialty = st.text_input("Specialty", placeholder="e.g., Eye Doctor, Dentist, Cardiologist, ENT")

        if st.button("🔍 Find Top Doctors", type="primary"):
            if not city_name:
                st.warning("⚠️ Please enter a city name.")
            elif not specialty:
                st.warning("⚠️ Please enter a specialty (e.g., Eye Doctor, Dentist).")
            else:
                import json, pandas as pd

                prompt = f"""You are a medical directory listing specialist for India.
Task: Return the 5 most reputable and well-known {specialty} hospitals or clinics in {city_name}, India.

Selecting criteria (apply in order):
1. Pick institutions famous SPECIFICALLY in {city_name} for {specialty}.
2. Rank by national/regional reputation — choose the MOST well-known ones only.
3. Use only real, verifiable institutions. Do NOT invent names.
4. The list must be the SAME every time for this city and specialty — do not vary it.

Return ONLY a valid JSON array — no explanation, no markdown, no extra text — with exactly 5 objects:
[
  {{"name": "<hospital or clinic name>", "address": "<area/locality, {city_name}>", "specialty": "{specialty}", "contact": "<landline or 'Contact hospital directly'>"}},
  ...
]

IMPORTANT: Output ONLY the JSON array. Nothing else."""

                with st.spinner(f"🤖 Finding top {specialty} doctors in {city_name}..."):
                    try:
                        if not configure_gemini():
                            st.stop()
                        _model = genai.GenerativeModel(
                            'gemini-2.5-flash',
                            generation_config=genai.types.GenerationConfig(
                                temperature=0.0,
                                top_p=1,
                                top_k=1,
                            )
                        )
                        response = _model.generate_content(prompt)
                        raw = response.text.strip()

                        # Strip markdown code fences if present
                        if raw.startswith("```"):
                            raw = raw.split("```")[1]
                            if raw.startswith("json"):
                                raw = raw[4:]
                        raw = raw.strip()

                        doctors = json.loads(raw)

                        if doctors:
                            st.success(f"✅ Top {len(doctors)} **{specialty}** specialists in **{city_name}**")

                            rows = []
                            for i, doc in enumerate(doctors, 1):
                                rows.append({
                                    "#": i,
                                    "🏥 Name": doc.get("name", "N/A"),
                                    "📍 Address": doc.get("address", city_name),
                                    "🩺 Specialty": doc.get("specialty", specialty),
                                    "📞 Contact": doc.get("contact", "Contact hospital directly"),
                                })

                            df = pd.DataFrame(rows)
                            st.dataframe(df, use_container_width=True, hide_index=True)

                            st.info("ℹ️ Results are AI-generated based on known medical institutions. Please verify contact details before visiting.")
                        else:
                            st.info("No results returned. Try a different specialty or city.")

                    except json.JSONDecodeError:
                        # Fallback: show raw text if JSON parsing fails
                        st.info(f"**Top {specialty} Specialists in {city_name}:**")
                        st.write(response.text)
                    except Exception as e:
                        st.error(f"❌ Error: {e}")


if __name__ == "__main__":
    if not st.session_state['authenticated']:
        login()
    else:
        main_app()
