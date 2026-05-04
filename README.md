# ⚖️ LegalMind RAG
### AI-Powered Legal Document Q&A System

![Python](https://img.shields.io/badge/Python-3.9-blue)
![Weaviate](https://img.shields.io/badge/Weaviate-Vector_DB-green)
![Groq](https://img.shields.io/badge/Groq-LLM-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)

## 🎯 What This Does
Ask any legal question and get precise answers
from real legal documents with source citations!

## 🏗️ Architecture
User Question → Vector Search → LLM → Answer

## 🛠️ Tech Stack
- Weaviate → Vector Database
- Flask    → Embedding Server  
- Groq     → LLM (Llama 3.3 70B)
- Streamlit→ Web Interface

## 🚀 Quick Start
pip install -r requirements.txt
streamlit run app.py

