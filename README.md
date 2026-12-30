# AI-Powered Career Guidance Chatbot
Suggests career paths, skills and resources from profile input (basic prototype).

## Features
- Career matching with TF-IDF and cosine similarity
- 12 career paths
- Resume upload with skill detection
- Downloadable career report
- Skill gap chart and learning roadmap
- Profile history in SQLite (only with consent)
- RAG chat: retrieves career records and sends them to an LLM

## Run
    pip install -r requirements.txt
    python -m streamlit run app.py

For LLM answers set the environment variable `ANTHROPIC_API_KEY` (paid API). Never commit the key.
Windows CMD: `set ANTHROPIC_API_KEY=your_key`

## Limitations
Career data is a small hand-written sample, not the O*NET database. Retrieval uses TF-IDF, not embeddings.

## AI disclosure
The code was written with the help of Claude (Anthropic).
