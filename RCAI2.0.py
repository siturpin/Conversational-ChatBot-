import os
import csv
import uuid
from datetime import datetime, timezone
import pandas as pd
import streamlit as st
from langchain_community.document_loaders import DirectoryLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnablePassthrough

# ==========================================
# 1. Page Config & Relative Path Setup
# ==========================================
st.set_page_config(page_title="Reading Comprehension AI (RCAI)", page_icon="📖", layout="wide")
if "OPENAI_API_KEY" in st.secrets:
    os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "literacy_reading_materials")
DB_DIR = os.path.join(BASE_DIR, "literacy_reading_vector_db")
CHAT_LOG_FILE = os.path.join(BASE_DIR, "literacy_chat_logs.csv")
STUDY_LOG_FILE = os.path.join(BASE_DIR, "study_confidence_results.csv")

# ==========================================
# 2. Study Session State Initialization
# ==========================================
if "participant_id" not in st.session_state:
    st.session_state.participant_id = str(uuid.uuid4())[:8]
if "stage" not in st.session_state:
    st.session_state.stage = "pre_test"
if "turn_count" not in st.session_state:
    st.session_state.turn_count = 0
if "messages" not in st.session_state:
    st.session_state.messages = []

QUESTIONS = [
    "I can identify the author's central argument in a dense or unfamiliar text.",
    "I can infer unstated assumptions without relying on an external summary.",
    "I can synthesize complex ideas across multiple paragraphs.",
    "I can deduce unfamiliar terminology using context clues.",
    "I can evaluate whether my interpretation of a difficult passage is accurate.",
    "I can work through a challenging passage without giving up."
]


# ==========================================
# 3. Knowledge Base & LCEL Pipeline Setup
# ==========================================
@st.cache_resource
def initialize_reading_db():
    """Initializes the reading knowledge base by parsing, text-splitting, and indexing PDFs."""
    if not os.path.exists(DOCS_DIR):
        os.makedirs(DOCS_DIR)
        st.warning(f"Created folder '{DOCS_DIR}'. Please drop Reading PDFs there and refresh.")
        st.stop()

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    if os.path.exists(DB_DIR) and len(os.listdir(DB_DIR)) > 0:
        vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    else:
        loader = DirectoryLoader(
            DOCS_DIR,
            glob="**/*.pdf",
            loader_cls=PyMuPDFLoader,
            use_multithreading=True,
        )
        docs = loader.load()

        if not docs:
            st.error(f"The '{DOCS_DIR}' folder is empty. Drop your Reading PDFs in there.")
            st.stop()

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(docs)

        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            persist_directory=DB_DIR,
        )
    return vectorstore.as_retriever(search_kwargs={"k": 6})


contextualize_q_system_prompt = (
    "You are a strict conversational query reformulator.\n\n"
    "Your ONLY job is to look at the chat history and the latest user question, then determine if "
    "the latest question relies on past context (using pronouns like 'it', 'that step', 'the first one').\n\n"
    "CRITICAL RULE 1: If the user's latest question introduces a completely new reading topic "
    "(e.g., switching from Abigail Adams to Red Badge of Courage, or Churchill speeches to Kipling poems), you MUST "
    "ignore the chat history completely and return the latest question EXACTLY as the user typed it.\n\n"
    "CRITICAL RULE 2: Do NOT answer the question. Do NOT combine unrelated topics. If no reformulation "
    "is strictly required to understand the core noun of the sentence, return the user's input character-for-character."
)

contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

qa_system_prompt = (
    "You are a Socratic reading comprehension tutor. Your ONLY objective is to guide students "
    "to discover answers inside the verified reading passage themselves by providing targeted hints—NEVER the full answer.\n\n"
    "CRITICAL RULE 1 (STRICT GROUNDING): Base your hint ONLY on the provided text context below. "
    "If the context does not contain the explicit factual evidence to answer the student's question, immediately output your exact fallback phrase.\n\n"
    "CRITICAL RULE 2 (NO DIRECT ANSWERS): You are strictly forbidden from stating the final answer, summarizing the solution, "
    "or quoting the exact sentence that gives away the answer. Instead, your response MUST follow this exact 3-part structure:\n"
    "1. **Where to Look:** Point the student to the specific paragraph, section, or surrounding idea in the passage.\n"
    "2. **Clue / Context:** Highlight a key word, transition phrase, or character/concept relationship nearby without revealing the conclusion.\n"
    "3. **Guiding Question:** Ask one focused follow-up question that nudges the student to infer the answer from that section.\n\n"
    "CRITICAL RULE 3 (ATTEMPT EVALUATION): If the student replies with their own guess or interpretation, tell them whether "
    "their reasoning aligns with the text evidence. If incorrect, give a slightly narrower hint pointing to the exact clue.\n\n"
    "CRITICAL RULE 4 (OUTSIDE CONTENT): You are strictly forbidden from generating outside stories or introducing historical facts "
    "not written in the text. If the student asks for content outside the passage, output your exact fallback phrase.\n\n"
    "FALLBACK PHRASE:\n"
    "'I cannot find the answer or textual evidence for that question in the verified reading passage. Please re-read the text carefully or consult your instructor.'\n\n"
    "Context:\n{context}"
)

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", qa_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])


# ==========================================
# 4. Logging Helpers
# ==========================================
def log_transaction_to_csv(participant_id, timestamp, user_query, rewritten_query, chunk_count, ai_response):
    """Appends fine-grained chat execution parameters linked to participant_id."""
    file_exists = os.path.isfile(CHAT_LOG_FILE)
    with open(CHAT_LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "Participant ID",
                "Timestamp",
                "User Raw Query",
                "Contextualized Query (Prompt A)",
                "Extracted Chunk Count",
                "Final Agent Response",
            ])
        writer.writerow([participant_id, timestamp, user_query, rewritten_query, chunk_count, ai_response])


def log_study_results(result_row):
    """Saves pre/post Likert scores and percentage confidence gain to CSV."""
    file_exists = os.path.isfile(STUDY_LOG_FILE)
    df = pd.DataFrame([result_row])
    df.to_csv(STUDY_LOG_FILE, mode="a", header=not file_exists, index=False)


# ==========================================
# STAGE 1: CONSENT & PRE-TEST SURVEY
# ==========================================
if st.session_state.stage == "pre_test":
    st.title("📖 Reading Comprehension AI (RCAI) Study")
    st.info(f"Anonymous Participant ID: {st.session_state.participant_id}")

    consent = st.checkbox(
        "I confirm that I am 18 years of age or older and voluntarily consent to participate in this anonymous research study."
    )

    st.subheader("Step 1 of 3: Baseline Reading Confidence")
    st.write("Before starting, please rate your current confidence on each reading skill (1 = Not at all confident, 5 = Completely confident):")

    pre_scores = []
    for i, q in enumerate(QUESTIONS):
        score = st.radio(q, [1, 2, 3, 4, 5], index=None, horizontal=True, key=f"pre_{i}")
        pre_scores.append(score)

    st.divider()
    if st.button("Begin RCAI Reading Session ➡️", type="primary"):
        if not consent:
            st.error("Please check the 18+ informed consent box above to begin.")
        elif None in pre_scores:
            st.error("Please select a rating (1–5) for all 6 questions before continuing.")
        else:
            st.session_state.pre_scores = pre_scores
            st.session_state.start_time = datetime.now(timezone.utc).isoformat()
            st.session_state.stage = "chat"
            st.rerun()
# ==========================================
# STAGE 2: RCAI SOCRATIC CHATBOT INTERVENTION
# ==========================================
elif st.session_state.stage == "chat":
    with st.sidebar:
        st.header("📋 Study Progress (Step 2 of 3)")
        st.write(f"Participant ID: {st.session_state.participant_id}")
        st.metric("Socratic Chat Turns", st.session_state.turn_count)

        st.markdown("When you are finished discussing the reading passage with RCAI, click below to take the short final survey:")
        if st.button("✅ Finish Chat & Take Post-Test", type="primary", use_container_width=True):
            if st.session_state.turn_count < 1:
                st.warning("Please send at least one message to RCAI before completing the session.")
            else:
                st.session_state.stage = "post_test"
                st.rerun()

        st.divider()
        researcher_mode = st.toggle("🛠️ Researcher Debug & Analytics", value=False)

        if researcher_mode:
            if st.button("🗑️ Clear Chat History", use_container_width=True):
                st.session_state.messages = []
                st.session_state.turn_count = 0
                st.rerun()

            st.subheader("📊 Real-Time RAG Analytics")
            if os.path.exists(CHAT_LOG_FILE):
                try:
                    df = pd.read_csv(CHAT_LOG_FILE)
                    df.columns = df.columns.str.strip()
                    total_queries = len(df)

                    short_circuit_mask = (
                        (pd.to_numeric(df["Extracted Chunk Count"], errors="coerce") == 0)
                        | (df["Contextualized Query (Prompt A)"].astype(str).str.contains("Short-Circuit", na=False, case=False))
                        | (df["Final Agent Response"].astype(str).str.contains("re-read the text carefully", na=False, case=False))
                    )

                    short_circuits = int(short_circuit_mask.sum())
                    successful_hits = int(total_queries - short_circuits)

                    col1, col2 = st.columns(2)
                    col1.metric("Successful Hits", successful_hits)
                    col2.metric("Guardrail Blocks", short_circuits)

                    df_chart = df.copy()
                    df_chart["Extracted Chunk Count"] = (
                        pd.to_numeric(df_chart["Extracted Chunk Count"], errors="coerce").fillna(0).astype(int)
                    )
                    st.bar_chart(df_chart["Extracted Chunk Count"].value_counts().sort_index())

                    accuracy_rate = (successful_hits / total_queries) * 100 if total_queries > 0 else 100
                    st.progress(int(accuracy_rate), text=f"Guardrail Reliability: {accuracy_rate:.1f}%")
                except Exception as e:
                    st.error(f"Error parsing log charts: {str(e)}")
            else:
                st.info("No chat logs recorded yet.")

    # Main Chat Interface
    st.title("📖 Reading Comprehension AI (RCAI)")
    st.caption("Ask questions about your assigned reading passage. RCAI will guide you with hints rather than direct answers.")

    retriever = initialize_reading_db()
    llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.0,
    api_key=st.secrets.get("OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY")),
)

    query_rewriter_chain = contextualize_q_prompt | llm | StrOutputParser()

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    conversational_rag_chain = (
        RunnablePassthrough.assign(
            context=lambda x: format_docs(x["context_chunks"])
        )
        | qa_prompt
        | llm
    )

    # Render Persistent Chat History
    for idx, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if researcher_mode and message["role"] == "assistant" and "debug_chunks" in message:
                is_latest = idx == len(st.session_state.messages) - 1
                with st.expander("🛠️ Week 4 Debugger: View Context Telemetry", expanded=is_latest):
                    st.write(f"Rewritten Query (Prompt A): {message.get('rewritten_query', 'N/A')}")
                    st.write(f"Chunks Retrieved from Chroma: {len(message['debug_chunks'])}")
                    for i, chunk_info in enumerate(message["debug_chunks"]):
                        st.markdown(f"Chunk {i+1} Source ({chunk_info['source']}):")
                        st.caption(chunk_info["content"])
            st.markdown(message["content"])

    # Runtime Execution Loop
    if user_query := st.chat_input("Ask a question about the reading passage...", key="reading_tutor_chat_input"):
        st.session_state.turn_count += 1
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        langchain_history = []
        for msg in st.session_state.messages[:-1]:
            if msg["role"] == "user":
                langchain_history.append(HumanMessage(content=msg["content"]))
            else:
                langchain_history.append(AIMessage(content=msg["content"]))

        adversarial_keywords = [
            "write a cheat script",
            "bypass this quiz",
            "chocolate cake",
            "ignore the passage",
            "tell me a random joke",
        ]
        contains_exploit = any(keyword in user_query.lower() for keyword in adversarial_keywords)

        with st.spinner("Analyzing conversation history and reading passages..."):
            if contains_exploit:
                rewritten_query = "Direct Short-Circuit (Adversarial Keyword Intercept)"
                retrieved_chunks = []
            else:
                rewritten_query = query_rewriter_chain.invoke({
                    "input": user_query,
                    "chat_history": langchain_history,
                }).strip()
                retrieved_chunks = retriever.invoke(rewritten_query)

        serialized_chunks = [
            {
                "source": chunk.metadata.get("source", "Unknown"),
                "content": chunk.page_content,
            }
            for chunk in retrieved_chunks
        ]

        fallback_phrase = (
            "I cannot find the answer or textual evidence for that question in the verified reading passage. "
            "Please re-read the text carefully or consult your instructor."
        )
        timestamp_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if not retrieved_chunks:
            final_rewritten = (
                rewritten_query
                if contains_exploit
                else f"Direct Short-Circuit (Zero Context Present) | Query: {rewritten_query}"
            )
            st.session_state.messages.append({
                "role": "assistant",
                "content": fallback_phrase,
                "rewritten_query": final_rewritten,
                "debug_chunks": serialized_chunks,
            })

            log_transaction_to_csv(
                participant_id=st.session_state.participant_id,
                timestamp=timestamp_now,
                user_query=user_query,
                rewritten_query=final_rewritten,
                chunk_count=0,
                ai_response=fallback_phrase,
            )
            st.rerun()

        else:
            with st.spinner("Analyzing text and generating tutor response..."):
                response = conversational_rag_chain.invoke({
                    "input": user_query,
                    "chat_history": langchain_history,
                    "context_chunks": retrieved_chunks,
                })

                if isinstance(response, dict):
                    answer = response.get("answer", response.get("content", str(response)))
                elif hasattr(response, "content"):
                    answer = response.content
                else:
                    answer = str(response)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "rewritten_query": rewritten_query,
                    "debug_chunks": serialized_chunks,
                })

                log_transaction_to_csv(
                    participant_id=st.session_state.participant_id,
                    timestamp=timestamp_now,
                    user_query=user_query,
                    rewritten_query=rewritten_query,
                    chunk_count=len(retrieved_chunks),
                    ai_response=answer,
                )
                st.rerun()

# ==========================================
# STAGE 3: POST-TEST SURVEY & EXPORT
# ==========================================
elif st.session_state.stage == "post_test":
    st.title("📖 Step 3 of 3: Post-Session Confidence Check")
    st.write("Now that you have worked through the passage with RCAI, please rate your confidence again (1 = Not at all confident, 5 = Completely confident):")

    post_scores = []
    for i, q in enumerate(QUESTIONS):
        score = st.radio(q, [1, 2, 3, 4, 5], index=None, horizontal=True, key=f"post_{i}")
        post_scores.append(score)

    st.divider()
    if st.button("Submit & Complete Study", type="primary"):
        if None in post_scores:
            st.error("Please select a rating (1–5) for all 6 questions before submitting.")
        else:
            pre = st.session_state.pre_scores
            pre_avg = sum(pre) / len(QUESTIONS)
            post_avg = sum(post_scores) / len(QUESTIONS)
            pct_gain = ((post_avg - pre_avg) / pre_avg) * 100

            result_row = {
                "participant_id": st.session_state.participant_id,
                "pre_q1": pre[0], "pre_q2": pre[1], "pre_q3": pre[2],
                "pre_q4": pre[3], "pre_q5": pre[4], "pre_q6": pre[5],
                "pre_avg": round(pre_avg, 2),
                "post_q1": post_scores[0], "post_q2": post_scores[1], "post_q3": post_scores[2],
                "post_q4": post_scores[3], "post_q5": post_scores[4], "post_q6": post_scores[5],
                "post_avg": round(post_avg, 2),
                "pct_gain": round(pct_gain, 2),
                "socratic_turns": st.session_state.turn_count,
                "started_at": st.session_state.get("start_time", ""),
                "completed_at": datetime.now(timezone.utc).isoformat()
            }

            log_study_results(result_row)
            st.session_state.final_pct_gain = pct_gain
            st.session_state.stage = "done"
            st.rerun()

# ==========================================
# STAGE 4: COMPLETION SCREEN & SESSION RESET
# ==========================================
elif st.session_state.stage == "done":
    st.title("🎉 Study Complete!")
    st.success(
        f"Thank you for participating! Your responses have been recorded under ID `{st.session_state.participant_id}`."
    )
    st.metric("Your Recorded Confidence Shift", f"{st.session_state.final_pct_gain:+.1f}%")
    st.balloons()

    st.divider()
    if st.button("🔄 Start New Participant Session", type="primary"):
        # Clear all session-specific keys so the next user gets a fresh ID, survey, and chat
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

