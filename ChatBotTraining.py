import os
import csv
from datetime import datetime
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
# 1. Configuration Setup (Absolute Paths - EdTech Refactor)
# ==========================================
BASE_DIR = r"C:\Users\shane\OneDrive - Full Sail University"
DOCS_DIR = os.path.join(BASE_DIR, "literacy_reading_materials")
DB_DIR = os.path.join(BASE_DIR, "literacy_reading_vector_db")
LOG_FILE = os.path.join(BASE_DIR, "literacy_chat_logs.csv")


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


# ==========================================
# 2. Memory Framework & Advanced Prompt Tuning
# ==========================================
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
# 3. Streamlit Interface & Visual Dashboard Setup
# ==========================================
st.set_page_config(page_title="AI Reading Comprehension Companion", page_icon="📖", layout="wide")
st.title("📖 Reading Comprehension AI (RCAI)")
st.caption("")


def render_visualization_dashboard():
    """Renders session controls and real-time RAG analytics from literacy_chat_logs.csv."""
    st.sidebar.header("⚙️ Session Controls")

    if st.sidebar.button("🗑️ Clear Chat / Reset Session", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.sidebar.divider()
    st.sidebar.header("📊 Real-Time RAG Analytics Dashboard")

    if os.path.exists(LOG_FILE):
        try:
            df = pd.read_csv(LOG_FILE)
            df.columns = df.columns.str.strip()
            total_queries = len(df)

            short_circuit_mask = (
                (pd.to_numeric(df["Extracted Chunk Count"], errors="coerce") == 0)
                | (df["Contextualized Query (Prompt A)"].astype(str).str.contains("Short-Circuit", na=False, case=False))
                | (df["Final Agent Response"].astype(str).str.contains("re-read the text carefully", na=False, case=False))
            )

            short_circuits = int(short_circuit_mask.sum())
            successful_hits = int(total_queries - short_circuits)

            col1, col2 = st.sidebar.columns(2)
            col1.metric("Successful Hits", successful_hits)
            col2.metric("Guardrail Blocks", short_circuits)

            st.sidebar.subheader("Vector Chunk Extraction Metrics")
            df_chart = df.copy()
            df_chart["Extracted Chunk Count"] = (
                pd.to_numeric(df_chart["Extracted Chunk Count"], errors="coerce").fillna(0).astype(int)
            )
            chunk_counts = df_chart["Extracted Chunk Count"].value_counts().sort_index()
            st.sidebar.bar_chart(chunk_counts)

            st.sidebar.subheader("System Accuracy Posture")
            accuracy_rate = (successful_hits / total_queries) * 100 if total_queries > 0 else 100
            st.sidebar.progress(int(accuracy_rate), text=f"Pipeline Guardrail Reliability: {accuracy_rate:.1f}%")

            if st.sidebar.button("🔄 Force Chart Refresh"):
                st.rerun()

        except Exception as e:
            st.sidebar.error(f"Error parsing log charts: {str(e)}")
    else:
        st.sidebar.info("📉 No telemetry data generated yet. Submit a reading query to populate visual metrics graphs!")


render_visualization_dashboard()

# Initialize core model components
retriever = initialize_reading_db()
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)

# --- ENGINE ARCHITECTURE VIA LCEL PIPELINES ---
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

# Initialize Session State & Render Persistent Chat + Debugger History
if "messages" not in st.session_state:
    st.session_state.messages = []

for idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and "debug_chunks" in message:
            is_latest = idx == len(st.session_state.messages) - 1
            with st.expander("🛠️ Week 4 Debugger: View Context Telemetry", expanded=is_latest):
                st.write(f"**Rewritten Query (Prompt A):** `{message.get('rewritten_query', 'N/A')}`")
                st.write(f"**Chunks Retrieved from Chroma:** {len(message['debug_chunks'])}")
                for i, chunk_info in enumerate(message["debug_chunks"]):
                    st.markdown(f"**Chunk {i+1} Source ({chunk_info['source']}):**")
                    st.caption(chunk_info["content"])
        st.markdown(message["content"])


# ==========================================
# 4. Automated Telemetry CSV Logging Routine
# ==========================================
def log_transaction_to_csv(timestamp, user_query, rewritten_query, chunk_count, ai_response):
    """Appends fine-grained execution parameters to a local file for research auditability."""
    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "Timestamp",
                "User Raw Query",
                "Contextualized Query (Prompt A)",
                "Extracted Chunk Count",
                "Final Agent Response",
            ])
        writer.writerow([timestamp, user_query, rewritten_query, chunk_count, ai_response])


# ==========================================
# 5. Runtime Execution Loop Block
# ==========================================
if user_query := st.chat_input("Ask a question about the reading passage...", key="reading_tutor_chat_input"):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    langchain_history = []
    for msg in st.session_state.messages[:-1]:
        if msg["role"] == "user":
            langchain_history.append(HumanMessage(content=msg["content"]))
        else:
            langchain_history.append(AIMessage(content=msg["content"]))

    # Hardened EdTech Adversarial Interceptor Check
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
            # Step 1: Capture the exact reformulated query from Prompt A
            rewritten_query = query_rewriter_chain.invoke({
                "input": user_query,
                "chat_history": langchain_history,
            }).strip()

            # Step 2: Retrieve top-k chunks using the contextualized query
            retrieved_chunks = retriever.invoke(rewritten_query)

    # Serialize chunk data so it persists across st.rerun()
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

    # -----------------------------------------------------------------
    # REACTIVE GENERATION ROUTING
    # -----------------------------------------------------------------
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
                timestamp=timestamp_now,
                user_query=user_query,
                rewritten_query=rewritten_query,
                chunk_count=len(retrieved_chunks),
                ai_response=answer,
            )
            st.rerun()
