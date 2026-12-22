"""Streamlit chat UI. Run with: streamlit run app.py"""
import logging

import streamlit as st

from rag import answer_question, get_llm, get_vectorstore

logging.basicConfig(level=logging.INFO)


@st.cache_resource(show_spinner="Loading the search index...")
def load_resources():
    return get_vectorstore(), get_llm()


def main():
    st.set_page_config(page_title="Pitchside AI", page_icon="⚽")
    st.title("⚽ Pitchside AI")
    st.caption("Ask about football rules, VAR and World Cup history. Each question is answered on its own.")

    try:
        store, llm = load_resources()
    except Exception as error:
        logging.exception("Startup failed")
        st.error(f"Could not start: {error}")
        st.stop()

    history = st.session_state.setdefault("history", [])
    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask a football question...")
    if not question:
        return

    history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the documents..."):
                answer, docs = answer_question(question, store, llm)
        except Exception:
            logging.exception("Answering failed")
            st.error("The language model request failed. Check your key and rate limit, then try again.")
            return
        st.markdown(answer)
        with st.expander("📄 Retrieved sources"):
            for i, doc in enumerate(docs, 1):
                st.markdown(f"**Chunk {i}**: `{doc.metadata.get('source', 'unknown')}`")
                st.text(doc.page_content[:300] + "...")

    history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
