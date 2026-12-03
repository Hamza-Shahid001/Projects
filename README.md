# Projects

Personal workspace for my software and AI projects, organised by skill level.

## Structure

| Folder | Contents |
|--------|----------|
| [`Beginner/`](Beginner/README.md) | Beginner-level projects: [PDF Chatbot](Beginner/PDF_Chatbot/README.md) and [Multi-Agent Researcher](Beginner/Research_Agent/README.md) |

Each project has its own folder and README with setup and run instructions. Start with the README in the folder you want to use.

## Requirements

- Python 3 for the Python projects
- API keys for the services a project uses. Store them in a `.env` file inside the project folder. Never commit `.env` files; the project `.gitignore` files already exclude them.

## Layout

```
Projects/
├── Beginner/
│   ├── PDF_Chatbot/       # PDF question-answering app (Streamlit + Claude)
│   ├── Research_Agent/    # Multi-agent research app (Streamlit + OpenAI Agents SDK)
│   └── README.md
└── README.md
```
