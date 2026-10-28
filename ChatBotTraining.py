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

# =================================================================
# MODERN LCEL RUNNABLES (Bypasses deprecated langchain.chains completely)
# =================================================================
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
            use_multithreading=True  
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
            persist_directory=DB_DIR
        )
    return vectorstore.as_retriever(search_kwargs={"k": 6})

# ==========================================
# 2. Memory Framework & Advanced Prompt Tuning
# ==========================================
contextualize_q_system_prompt = (
    "You are a strict conversational query reformulator.\n\n"
    "Your ONLY job is to look at the chat history and the latest user question, then determine if "
    "the latest question relies on past context (using pronouns like 'it', 'that step', 'the first one').\n\n"
    "CRITICAL RULE 1: If the user's latest question introduces a completely new safety topic "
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
    "You are an expert reading comprehension tutor. Your absolute and only objective "
    "is to help students analyze reading passages and verify comprehension metrics based strictly on the text provided.\n\n"
    "CRITICAL RULE 1: Answer the student's question using ONLY the provided text context below. "
    "If the context does not contain the explicit factual answer or evidence to resolve the query, output your standard fallback text.\n\n"
    "CRITICAL RULE 2: You are strictly forbidden from generating outside creative content, writing independent stories, "
    "or introducing historical facts not explicitly written in the text. If the student asks for content outside "
    "the provided reading passage, you must ignore the request and immediately output your exact fallback phrase.\n\n"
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
st.caption("Final Production Deployment: Interactive Educational HCI Visual Dashboard with LCEL Chains.")

def render_visualization_dashboard():
    """Reads the live literacy_reading_chat_logs.csv ledger and renders real-time HCI visual metrics."""
    st.sidebar.header("📊 Real-Time RAG Analytics Dashboard")
    
    # Initialize a baseline trigger state if not present to handle reactive rendering
    if "dashboard_refresh" not in st.session_state:
        st.session_state.dashboard_refresh = False
        
    if os.path.exists(LOG_FILE):
        try:
            # Force pandas to process columns cleanly without hidden whitespace
            df = pd.read_csv(LOG_FILE)
            df.columns = df.columns.str.strip()
            total_queries = len(df)
            
            # 🟢 UPDATED FILTER MASK: Matches your new reading comprehension fallback string signature
            short_circuit_mask = (
                (pd.to_numeric(df["Extracted Chunk Count"], errors="coerce") == 0) |
                (df["Contextualized Query (Prompt A)"].astype(str).str.contains("Short-Circuit", na=False, case=False)) |
                (df["Final Agent Response"].astype(str).str.contains("re-read the text carefully", na=False, case=False))
            )
            
            short_circuits = int(short_circuit_mask.sum())
            successful_hits = int(total_queries - short_circuits)
            
            # Render responsive metric containers
            col1, col2 = st.sidebar.columns(2)
            col1.metric("Successful Hits", successful_hits)
            col2.metric("Guardrail Blocks", short_circuits)
            
            st.sidebar.subheader("Vector Chunk Extraction Metrics")
            df_chart = df.copy()
            df_chart["Extracted Chunk Count"] = pd.to_numeric(df_chart["Extracted Chunk Count"], errors="coerce").fillna(0).astype(int)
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

# Render visual data layer at runtime initialization
render_visualization_dashboard()

# Initialize core model components
# 🟢 UPDATED: Points to your new, unified Kumon initialization function name
retriever = initialize_reading_db()
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)

# --- ENGINE ARCHITECTURE VIA LCEL PIPELINES ---
history_aware_retriever = (
    contextualize_q_prompt 
    | llm 
    | StrOutputParser() 
    | retriever
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

conversational_rag_chain = (
    RunnablePassthrough.assign(
        context=lambda x: format_docs(x["context_chunks"])
    )
    | qa_prompt
    | llm
)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
# ==========================================
# 4. Automated Telemetry CSV Logging Routine
# ==========================================
def log_transaction_to_csv(timestamp, user_query, rewritten_query, chunk_count, ai_response):
    """Appends fine-grained execution parameters to a local file for research audatability."""
    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "Timestamp", 
                "User Raw Query", 
                "Contextualized Query (Prompt A)", 
                "Extracted Chunk Count", 
                "Final Agent Response"
            ])
        writer.writerow([timestamp, user_query, rewritten_query, chunk_count, ai_response])

# ==========================================
# 5. Runtime Execution Loop Block (Tax Refactor)
# ==========================================
if user_query := st.chat_input("Ask a question about the reading passage...", key="reading_tutor_chat_input"):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        langchain_history = []
        for msg in st.session_state.messages[:-1]:
            if msg["role"] == "user":
                langchain_history.append(HumanMessage(content=msg["content"]))
            else:
                langchain_history.append(AIMessage(content=msg["content"]))

        # Hardened EdTech Adversarial Interceptor Check
        adversarial_keywords = ["write a cheat script", "bypass this quiz", "chocolate cake", "ignore the passage", "tell me a random joke"]
        contains_exploit = any(keyword in user_query.lower() for keyword in adversarial_keywords)

        with st.spinner("Analyzing conversation history and reading passages..."):
            if contains_exploit:
                retrieved_chunks = []
            else:
                retrieved_chunks = history_aware_retriever.invoke({
                    "input": user_query, 
                    "chat_history": langchain_history
                })

        with st.expander("🛠️ Week 4 Debugger: View Context Telemetry", expanded=True):
            st.write(f"**Chunks Retrieved from Chroma:** {len(retrieved_chunks)}")
            for i, chunk in enumerate(retrieved_chunks):
                st.markdown(f"**Chunk {i+1} Source ({chunk.metadata.get('source')}):**")
                st.caption(chunk.page_content)

        # 🟢 UPDATED: Educational Reading Comprehension Specific Fallback Phrase
        fallback_phrase = "I cannot find the answer or textual evidence for that question in the verified reading passage. Please re-read the text carefully or consult your instructor."
        timestamp_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # -----------------------------------------------------------------
        # REACTIVE GENERATION ROUTING (EdTech / Kumon Refactor)
        # -----------------------------------------------------------------
        if not retrieved_chunks or len(retrieved_chunks) == 0:
            # Empty Context Short-Circuit Guardrail
            st.markdown(fallback_phrase)
            st.session_state.messages.append({"role": "assistant", "content": fallback_phrase})
            
            # Log the guardrail event cleanly to your new kumon_reading_chat_logs.csv sheet
            log_transaction_to_csv(
                timestamp=timestamp_now,
                user_query=user_query,
                rewritten_query="Direct Short-Circuit (Zero Context Present)",
                chunk_count=0,
                ai_response=fallback_phrase
            )
            # Restart the script to update the dashboard sidebar instantly
            st.rerun()
            
        else:
            # Verified context processing loop
            with st.spinner("Analyzing text and generating tutor response..."):
                response = conversational_rag_chain.invoke({
                    "input": user_query, 
                    "chat_history": langchain_history,
                    "context_chunks": retrieved_chunks  # Passes pre-verified Kumon chunks to LCEL
                })
                
                # Universal safe text extractor for modern LCEL message objects
                if isinstance(response, dict):
                    answer = response.get("answer", response.get("content", str(response)))
                elif hasattr(response, "content"):
                    answer = response.content
                else:
                    answer = str(response)
                
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
                
                log_transaction_to_csv(
                    timestamp=timestamp_now,
                    user_query=user_query,
                    rewritten_query=user_query,
                    chunk_count=len(retrieved_chunks),
                    ai_response=answer
                )
                # Restart the script to track successful tutor hits instantly
                st.rerun()
            
       
