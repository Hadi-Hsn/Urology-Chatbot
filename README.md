# Urology Pre-Op & Post-Op Patient Assistant

AI-powered chatbot that helps urology patients with pre-operative and post-operative questions, built with Streamlit, OpenAI, and RAG.

## Architecture

```
User Question
     │
     ▼
┌─────────────────────────┐
│   OpenAI Agent (GPT-5) │
│   with tool calling      │
│                          │
│   Tools:                 │
│   ├─ RAG Search ────────►  FAISS vector store (Q&A.json embeddings)
│   └─ Web Search ────────►  DuckDuckGo (authoritative medical sources)
│                          │
│   Verification:          │
│   Cross-checks KB answers│
│   against AUA/EAU/NHS    │
└──────────┬──────────────┘
           │
           ▼
    Sourced, verified answer
    with safety disclaimers
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your OpenAI API key

```bash
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 3. Run

```bash
streamlit run app.py
```

That's it. The app will:

- Load the Q&A knowledge base
- Build embeddings on first run (cached for subsequent runs)
- Open a chat UI in your browser

## Project Structure

```
├── app.py              # Streamlit chat UI
├── agent.py            # OpenAI agent with tool calling
├── rag.py              # Knowledge base: load, embed, FAISS search
├── web_search.py       # DuckDuckGo web search (medical sources)
├── config.py           # Settings, system prompt, constants
├── Q&A.json            # Knowledge base (383 Q&A pairs)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
└── .cache/             # Auto-generated embedding cache
```

## Features

- **RAG with verification**: Retrieves relevant Q&A pairs, then cross-checks against trusted guidelines before answering
- **Web search**: Fetches latest information from AUA, EAU, NHS, MedlinePlus, Mayo Clinic, etc.
- **Red flag detection**: Automatically detects emergency symptoms and advises urgent care
- **Source transparency**: Every answer shows which knowledge base entries and web sources were used
- **Conversation context**: Maintains chat history for follow-up questions
- **Safety-first**: Never provides personalized medical decisions; always includes disclaimers

## Procedures Covered

- BPH: TURP, UroLift, Rezum, Aquablation, Laser Enucleation, GreenLight PVP, iTind, Simple Prostatectomy
- Stones: Ureteroscopy, ESWL, Ureteral Stent
- Cancer: Radical Prostatectomy, Radical Cystectomy
- Other: Penile Prosthesis, Hydrocele, Circumcision, Vasectomy, PCNL, and more
