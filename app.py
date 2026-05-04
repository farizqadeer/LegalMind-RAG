
import streamlit as st
import os
import sys

st.set_page_config(
    page_title="LegalMind RAG",
    page_icon="⚖️",
    layout="wide"
)

# ── HEADER ─────────────────────────────────
st.title("⚖️ LegalMind RAG")
st.caption("AI Legal Q&A · Llama 3.3 70B · Weaviate · Hybrid Search")
st.divider()

# ── LAYOUT ─────────────────────────────────
left, right = st.columns([1, 2], gap="large")

# ══ LEFT ═══════════════════════════════════
with left:

    st.markdown("### ⚙️ Settings")
    search_type = st.radio(
        "Search Method",
        ["Hybrid", "Semantic", "BM25"],
        index=0
    )
    num_chunks = st.slider(
        "Number of Sources",
        1, 10, 5
    )
    temperature = st.slider(
        "Temperature",
        0.0, 1.0, 0.1, 0.1
    )

    st.divider()
    st.markdown("### 💡 Quick Questions")

    quick_qs = [
        "What is self defence?",
        "What is mens rea?",
        "What is burden of proof?",
        "What is reasonable doubt?",
        "What is insanity defense?",
        "What is manslaughter?"
    ]

    for q in quick_qs:
        if st.button(q, key=q):
            st.session_state["q"] = q
            st.rerun()

# ══ RIGHT ══════════════════════════════════
with right:

    st.markdown("### ❓ Your Legal Question")

    question = st.text_area(
        "Question",
        value=st.session_state.get("q", ""),
        height=120,
        placeholder="Type your legal question here...",
        label_visibility="collapsed"
    )

    search = st.button(
        "🔍 Search Legal Documents",
        type="primary",
        use_container_width=True
    )

    if search and question.strip():
        with st.spinner("Searching..."):
            try:
                sys.path.append("/content")
                from generator import (
                    generate_answer,
                    extract_chunks
                )
                import weaviate

                # Connect to existing Weaviate
                try:
                    client = weaviate.connect_to_local(
                        port=8079,
                        grpc_port=50050
                    )
                except Exception:
                    from utils import suppress_subprocess_output
                    DRIVE = "/content/drive/MyDrive/LegalMindRAG"
                    with suppress_subprocess_output():
                        client = weaviate.connect_to_embedded(
                            persistence_data_path=f"{DRIVE}/vector_db",
                            environment_variables={
                                "ENABLE_API_BASED_MODULES":"true",
                                "ENABLE_MODULES":"text2vec-transformers,reranker-transformers",
                                "TRANSFORMERS_INFERENCE_API":"http://127.0.0.1:5000/",
                                "RERANKER_INFERENCE_API":"http://127.0.0.1:5000/"
                            }
                        )

                col = client.collections.get("LegalChunks")

                if search_type == "Hybrid":
                    res = col.query.hybrid(
                        query=question,
                        alpha=0.5,
                        limit=num_chunks
                    )
                elif search_type == "Semantic":
                    res = col.query.near_text(
                        query=question,
                        limit=num_chunks
                    )
                else:
                    res = col.query.bm25(
                        query=question,
                        limit=num_chunks
                    )

                chunks = extract_chunks(res)
                answer = generate_answer(
                    question=question,
                    chunks=chunks,
                    temperature=temperature,
                    max_tokens=600
                )
                client.close()

                st.divider()
                st.markdown("### ⚖️ Answer")
                st.success(answer)

                st.divider()
                st.markdown("### 📚 Sources")
                seen = []
                for chunk in chunks:
                    title = chunk.get("title","?")
                    if title not in seen:
                        seen.append(title)
                        with st.expander(f"📄 {title}"):
                            st.write(
                                chunk.get("chunk","")[:300]
                                + "..."
                            )

            except Exception as e:
                st.error(f"Error: {e}")
                st.info("Make sure all notebook cells are running!")

    elif search:
        st.warning("Please enter a question!")
    else:
        st.info("👈 Pick a quick question or type your own, then click Search!")
