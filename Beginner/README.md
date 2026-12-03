# Beginner Projects

A collection of beginner-level AI and Python projects. Each project lives in its own folder and has its own README with setup and run instructions.

## Projects

| Project | Folder | What it does |
|---------|--------|--------------|
| PDF Chatbot | [`PDF_Chatbot/`](PDF_Chatbot/README.md) | Upload a single PDF (textbook, manual) and ask it questions. Answers cite page numbers. |
| Multi-Agent Researcher | [`Research_Agent/`](Research_Agent/README.md) | Streamlit app where several AI agents plan, search the web, gather facts, and write a research report. |

## Quick start

Each project is independent, so set up only the one you want to use.

**PDF Chatbot**

```bash
cd PDF_Chatbot
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

**Multi-Agent Researcher**

See [`Research_Agent/README.md`](Research_Agent/README.md) for its setup steps.

## Requirements

- Python 3
- API keys for the services a project uses (for example, an Anthropic key for PDF Chatbot). Store keys in a `.env` file inside the project folder. Never commit `.env` files; each project's `.gitignore` already lists them.

## Folder layout

```
Beginner/
├── PDF_Chatbot/      # PDF question-answering app (Streamlit + Claude)
├── Research_Agent/   # Multi-agent research app (Streamlit + OpenAI Agents SDK)
└── README.md         # This file
```
