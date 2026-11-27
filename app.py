import os
from pathlib import Path
from textwrap import dedent

import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_community.vectorstores import FAISS


# ------------------------------------------------------------
# 1. Page setup and paths
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="MediCare AI | Health Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DOCTOR_IMAGE = BASE_DIR / "doctor_portrait.png"
FAISS_DIR = BASE_DIR / "faiss_index"


# ------------------------------------------------------------
# 2. Theme and layout styles
# ------------------------------------------------------------
st.markdown(
    dedent(
        """\
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --mc-bg: #080d20;
            --mc-panel: #101a38;
            --mc-purple: #9565ff;
            --mc-blue: #4b9cff;
            --mc-text: #f5f7ff;
            --mc-muted: #aeb9d7;
        }

        [data-testid="stAppViewContainer"] {
            background:
                radial-gradient(ellipse at 83% 12%, rgba(91, 55, 210, .25), transparent 34%),
                radial-gradient(ellipse at 8% 65%, rgba(40, 110, 220, .16), transparent 38%),
                #080d20;
            color: var(--mc-text);
        }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stToolbar"] { right: 1rem; }
        .block-container {
            max-width: 1380px;
            padding-top: 1.35rem;
            padding-bottom: 2.5rem;
        }
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

        .mc-brand {
            display: flex;
            align-items: center;
            gap: 13px;
            margin: 0 0 28px 0;
        }
        .mc-logo {
            width: 49px;
            height: 49px;
            border-radius: 16px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-size: 28px;
            font-weight: 800;
            background: linear-gradient(135deg, #a35bff, #368dff);
            box-shadow: 0 0 28px rgba(128, 91, 255, .28);
        }
        .mc-brand-name { color: #fff; font-size: 27px; line-height: 1.05; font-weight: 800; }
        .mc-brand-sub { color: #aab6d7; font-size: 10px; letter-spacing: 1.2px; margin-top: 5px; }
        .mc-online {
            margin-left: auto;
            border: 1px solid rgba(50, 220, 165, .35);
            color: #59e6b6;
            background: rgba(40, 190, 145, .09);
            padding: 8px 13px;
            border-radius: 25px;
            font-size: 11px;
            font-weight: 700;
            white-space: nowrap;
        }

        .mc-pill {
            display: inline-block;
            border: 1px solid rgba(160, 112, 255, .55);
            color: #cfb9ff;
            background: rgba(124, 78, 235, .13);
            padding: 8px 13px;
            border-radius: 30px;
            font-size: 10px;
            font-weight: 800;
            letter-spacing: 1px;
            margin: 10px 0 18px 0;
        }
        .mc-title {
            color: #fff;
            font-size: clamp(35px, 4vw, 54px);
            line-height: 1.08;
            font-weight: 800;
            letter-spacing: -1.8px;
            margin: 0 0 16px 0;
        }
        .mc-title span {
            background: linear-gradient(90deg, #b56cff, #52aaff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .mc-copy {
            color: #b2bddb;
            font-size: 14px;
            line-height: 1.75;
            max-width: 540px;
            margin-bottom: 14px;
        }
        .mc-image-caption {
            color: #96a6cc;
            font-size: 10px;
            text-align: center;
            margin: -4px 0 12px 0;
        }
        .mc-feature-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 12px;
            margin-top: 15px;
        }
        .mc-feature {
            min-height: 112px;
            padding: 16px;
            border-radius: 17px;
            border: 1px solid rgba(128, 151, 222, .24);
            background: linear-gradient(145deg, rgba(31, 45, 87, .88), rgba(13, 23, 51, .88));
            box-shadow: inset 0 1px 0 rgba(255,255,255,.035);
        }
        .mc-feature-icon { font-size: 23px; margin-bottom: 7px; }
        .mc-feature-title { color: #fff; font-size: 13px; font-weight: 800; margin-bottom: 5px; }
        .mc-feature-copy { color: #aebbdc; font-size: 10px; line-height: 1.55; }
        .mc-note {
            margin-top: 15px;
            border: 1px solid rgba(154, 103, 255, .45);
            border-left: 4px solid #a46aff;
            background: linear-gradient(100deg, rgba(76, 48, 145, .25), rgba(20, 32, 72, .78));
            border-radius: 13px;
            padding: 13px 15px;
            color: #afbbda;
            font-size: 10px;
            line-height: 1.6;
        }
        .mc-note strong { color: #fff; font-size: 12px; }

        .mc-chat-shell {
            border: 1px solid rgba(144, 111, 255, .55);
            border-radius: 23px;
            background: linear-gradient(155deg, rgba(17, 27, 62, .97), rgba(7, 15, 36, .98));
            padding: 18px 18px 12px 18px;
            box-shadow: 0 18px 55px rgba(0,0,0,.22), 0 0 32px rgba(109, 74, 255, .09);
        }
        .mc-chat-head {
            display: flex;
            align-items: center;
            gap: 11px;
            padding: 0 0 15px 0;
            border-bottom: 1px solid rgba(150, 166, 220, .16);
        }
        .mc-bot-icon {
            width: 43px;
            height: 43px;
            border-radius: 14px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 22px;
            background: linear-gradient(135deg, #935bff, #328eff);
        }
        .mc-chat-title { color: #fff; font-size: 15px; font-weight: 800; }
        .mc-chat-sub { color: #aab7d9; font-size: 10px; margin-top: 4px; }
        .mc-chat-online { margin-left: auto; color: #59e6b6; font-size: 10px; font-weight: 800; }
        .mc-welcome {
            margin: 14px 0 12px 0;
            padding: 13px 14px;
            border: 1px solid rgba(117, 143, 211, .23);
            border-radius: 14px;
            background: rgba(36, 53, 96, .52);
            color: #e9eeff;
            font-size: 12px;
            line-height: 1.65;
        }
        .mc-chat-label {
            color: #aebbdc;
            font-size: 10px;
            font-weight: 800;
            letter-spacing: .8px;
            margin: 16px 0 8px 2px;
        }
        div[data-testid="stChatMessage"] {
            background: rgba(25, 39, 78, .73);
            border: 1px solid rgba(124, 149, 218, .17);
            border-radius: 14px;
            padding: 10px 12px;
            margin: 8px 0;
        }
        div[data-testid="stChatMessage"] p {
            color: #eef2ff;
            font-size: 12px;
            line-height: 1.7;
        }
        div[data-testid="stChatInput"] {
            background: #111d3d;
            border: 1px solid rgba(145, 112, 255, .5);
            border-radius: 14px;
        }
        div[data-testid="stChatInput"] textarea { color: #fff; }
        div[data-testid="stChatInput"] textarea::placeholder { color: #95a4c9; }
        div[data-testid="stExpander"] {
            border: 1px solid rgba(130, 153, 221, .25);
            border-radius: 12px;
            background: rgba(17, 29, 61, .75);
        }
        .mc-footer {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 10px;
            margin-top: 25px;
            padding: 16px 18px;
            border: 1px solid rgba(119, 142, 211, .24);
            border-radius: 16px;
            background: linear-gradient(100deg, rgba(25, 39, 85, .9), rgba(31, 23, 83, .78));
        }
        .mc-footer-item { color: #aebadb; font-size: 10px; line-height: 1.5; }
        .mc-footer-item strong { color: #fff; display: block; font-size: 11px; margin-bottom: 2px; }

        @media (max-width: 850px) {
            .block-container { padding-left: 1rem; padding-right: 1rem; }
            .mc-title { font-size: 36px; }
            .mc-footer { grid-template-columns: repeat(2, 1fr); }
            .mc-brand-name { font-size: 22px; }
        }
        </style>
        """
    ),
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# 3. Load Gemini and FAISS once
# ------------------------------------------------------------
@st.cache_resource(show_spinner="Connecting to your healthcare knowledge base...")
def load_resources():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing from your .env file.")
    if not FAISS_DIR.exists():
        raise FileNotFoundError("faiss_index folder not found. Run python ingest.py first.")

    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    database = FAISS.load_local(
        str(FAISS_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        temperature=0.2,
    )
    return database, llm


def response_to_text(content):
    """Convert Gemini response content blocks into readable text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip()


# ------------------------------------------------------------
# 4. Header
# ------------------------------------------------------------
st.markdown(
    dedent(
        """\
        <div class="mc-brand">
            <div class="mc-logo">✚</div>
            <div>
                <div class="mc-brand-name">MediCare</div>
                <div class="mc-brand-sub">SMART HEALTH. ANYTIME. ANYWHERE.</div>
            </div>
            <div class="mc-online">● AI ASSISTANT READY</div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# 5. Load resources with friendly error handling
# ------------------------------------------------------------
try:
    database, llm = load_resources()
except Exception as exc:
    st.error(f"Could not connect to the chatbot services: {exc}")
    st.stop()


# ------------------------------------------------------------
# 6. Main two-column landing page
# ------------------------------------------------------------
left_col, right_col = st.columns([0.93, 1.07], gap="large")

with left_col:
    st.markdown(
        dedent(
            """\
            <div class="mc-pill">✦ YOUR PERSONAL HEALTH COMPANION</div>
            <div class="mc-title">Your Personal<br><span>AI Health Assistant</span></div>
            <div class="mc-copy">
                Get helpful health information, explore your healthcare documents,
                and receive clear, easy-to-understand answers powered by AI.
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    if DOCTOR_IMAGE.exists():
        st.image(str(DOCTOR_IMAGE), use_container_width=True)
        st.markdown('<div class="mc-image-caption">MediCare • Your health information companion</div>', unsafe_allow_html=True)
    else:
        st.warning("Doctor image not found. Put doctor_portrait.png beside app.py in your project folder.")

    st.markdown(
        dedent(
            """\
            <div class="mc-feature-grid">
                <div class="mc-feature">
                    <div class="mc-feature-icon">🩺</div>
                    <div class="mc-feature-title">AI Health Guidance</div>
                    <div class="mc-feature-copy">Ask questions and receive easy-to-understand educational information.</div>
                </div>
                <div class="mc-feature">
                    <div class="mc-feature-icon">📄</div>
                    <div class="mc-feature-title">PDF Knowledge Base</div>
                    <div class="mc-feature-copy">Find information from your uploaded healthcare documents.</div>
                </div>
                <div class="mc-feature">
                    <div class="mc-feature-icon">🤖</div>
                    <div class="mc-feature-title">Gemini AI Assistant</div>
                    <div class="mc-feature-copy">AI-powered conversations using Google Gemini API.</div>
                </div>
                <div class="mc-feature">
                    <div class="mc-feature-icon">🔎</div>
                    <div class="mc-feature-title">PDF Source References</div>
                    <div class="mc-feature-copy">Review the document sections used to prepare an answer.</div>
                </div>
            </div>
            <div class="mc-note">
                <strong>🛡 Your health matters.</strong><br>
                This assistant provides general educational information and does not replace professional medical advice.
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------
# 7. Right-side chat panel
# ------------------------------------------------------------
with right_col:
    st.markdown(
        dedent(
            """\
            <div class="mc-chat-shell">
                <div class="mc-chat-head">
                    <div class="mc-bot-icon">✚</div>
                    <div>
                        <div class="mc-chat-title">MediCare AI Assistant</div>
                        <div class="mc-chat-sub">Your health information companion</div>
                    </div>
                    <div class="mc-chat-online">● ONLINE</div>
                </div>
                <div class="mc-welcome">
                    👋 Hello! Welcome to MediCare AI.<br>
                    I can help you find information in your healthcare PDF.
                    Ask me a question about the document!
                </div>
            </div>
            <div class="mc-chat-label">💬 YOUR CONVERSATION</div>
            """
        ),
        unsafe_allow_html=True,
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Render previous conversation and its cited PDF snippets.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            sources = message.get("sources", [])
            if sources:
                with st.expander(f"📄 View PDF Sources ({len(sources)})"):
                    for index, source in enumerate(sources, start=1):
                        st.markdown(f"**Source {index} — {source['page']}**")
                        st.write(source["text"])

    question = st.chat_input("Ask your healthcare question...")

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching your healthcare PDF..."):
                    docs = database.similarity_search(question, k=4)

                if not docs:
                    answer = "I couldn't find relevant information in your uploaded healthcare document."
                    sources = []
                else:
                    context_parts = []
                    sources = []
                    for index, doc in enumerate(docs, start=1):
                        raw_page = doc.metadata.get("page")
                        page_label = f"Page {raw_page + 1}" if isinstance(raw_page, int) else "Page not listed"
                        context_parts.append(f"Source {index} ({page_label}):\n{doc.page_content}")
                        sources.append({"page": page_label, "text": doc.page_content})

                    context = "\n\n".join(context_parts)
                    prompt = f"""You are MediCare, a healthcare education assistant.
Answer the user's question using only the document context below.
- Give a clear, friendly answer in plain language.
- Use bullet points when useful.
- Do not invent facts or add medical advice not present in the document.
- If the document does not cover the question, say so clearly.
- Do not diagnose conditions or prescribe medication.
- For emergency symptoms, advise seeking emergency medical care.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:"""

                    with st.spinner("MediCare AI is preparing your answer..."):
                        response = llm.invoke(prompt)
                        answer = response_to_text(response.content)

                    if not answer:
                        answer = "Sorry, I couldn't generate an answer. Please try again."

                st.markdown(answer)
                if sources:
                    with st.expander(f"📄 View PDF Sources ({len(sources)})"):
                        for index, source in enumerate(sources, start=1):
                            st.markdown(f"**Source {index} — {source['page']}**")
                            st.write(source["text"])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })
            except Exception as exc:
                st.error(f"Unable to generate an answer: {exc}")


# ------------------------------------------------------------
# 8. Footer
# ------------------------------------------------------------
st.markdown(
    dedent(
        """\
        <div class="mc-footer">
            <div class="mc-footer-item"><strong>🛡 AI-Powered</strong>Document-based responses</div>
            <div class="mc-footer-item"><strong>🔒 Privacy-aware</strong>Use sample documents only</div>
            <div class="mc-footer-item"><strong>◷ Always available</strong>When your app is running</div>
            <div class="mc-footer-item"><strong>✚ For everyone</strong>Clear and simple information</div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)
