# Pitchside AI: Football RAG Chatbot

A chatbot that answers questions about football rules, VAR and World Cup history using retrieval-augmented generation (RAG), and shows the text it retrieved.

## How it works
Documents → 800-character chunks (100 overlap) → FastEmbed embeddings → FAISS index → top 3 chunks → Groq LLM → answer.

Stack: Python, LangChain, FastEmbed, FAISS, Groq, Streamlit.

## Run it
```
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # Windows: copy .env.example .env
# add your Groq key to .env
python ingest.py
streamlit run app.py
```

## Evaluation
`python evaluate.py` runs 20 questions, including 4 that the documents cannot answer. Results (openai/gpt-oss-120b, top 3): retrieval hit rate 16/16, keyword match 20/20. This is a small test set on 14 chunks, so it does not show general accuracy.

## Limitations
- Only three short documents.
- No conversation memory: each question is answered on its own.
- Run `python ingest.py` again after changing documents.
