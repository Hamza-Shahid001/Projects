# 📰 Multi-Agent Researcher System

A sophisticated, web-based research application powered by the **OpenAI Agents SDK** and **Gemini 2.5 Flash**, built with **Streamlit**. 

This system demonstrates a collaborative multi-agent architecture where distinct AI agents coordinate, search the web, collect facts, and synthesize comprehensive, publication-grade research reports.

---

## 🚀 Key Features

- **Multi-Agent Orchestration**: Real-time cooperation and handoffs between specialized triage, research, and editor agents.
- **Structured Planning & Execution**: Automatic planning of focus areas and targeted search queries for any given topic.
- **Web-Searching Tooling**: Real-time information gathering from the web using a custom search tool.
- **Fact Storage State**: Parallel storage and logging of critical facts discovered during the research process.
- **Beautiful Streamlit UI**: Fully interactive, tabbed dashboard displaying real-time agent workflow logs and final markdown reports.
- **Exportable Output**: One-click download button to save the finalized research report as a markdown (`.md`) file.

---

## 🤖 Multi-Agent Architecture

The workflow leverages the **OpenAI Agents SDK** to manage handoffs between three highly specialized agents:

```
            ┌───────────────────┐
            │    User Input     │
            └─────────┬─────────┘
                      │
                      ▼
            ┌───────────────────┐
            │   Triage Agent    │◄────────────────────────┐
            │  (Coordinator)    │                         │
            └─────────┬─────────┘                         │
                      │ (Handoff 1: Collect info)         │ (Handoff 2: Write Report)
                      ▼                                   │
            ┌───────────────────┐                         │
            │  Research Agent   ├─────────────────────────┘
            │  (Fact Gatherer)  │ 
            └───────────────────┘
                      │ (Uses WebSearchTool + save_important_fact)
                      ▼
            ┌───────────────────┐
            │   Editor Agent    │
            │   (Synthesizer)   │ ───► [Final Research Report]
            └───────────────────┘
```

1. **Triage Agent (Coordinator)**: 
   - Analyzes the user's research topic.
   - Devises a structured **Research Plan** (defines specific search queries and focus areas) returned as a Pydantic model.
   - Coordinates and initiates hands-off to the **Research Agent** and **Editor Agent**.

2. **Research Agent (Fact Gatherer)**:
   - Executes search queries using `WebSearchTool`.
   - Identifies and saves key findings/facts using a custom `save_important_fact` tool, updating the Streamlit session state in real time.
   - Provides a concise summary of the gathered research.

3. **Editor Agent (Synthesizer)**:
   - Receives the collected facts and research summaries.
   - Formulates a detailed outline and writes a cohesive, multi-page markdown report (minimum 1,000 words).
   - Returns a structured `ResearchReport` containing the title, outline, full report, source citations, and word count.

---

## 🛠️ Tech Stack

- **Frontend**: [Streamlit](https://streamlit.io/) (Interactive Web Application)
- **Agent Framework**: [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) (`openai-agents`)
- **LLM Engine**: `gemini-2.5-flash` (via the OpenAI-compatible Google Gemini API endpoint)
- **Dependency Management**: [uv](https://github.com/astral-sh/uv) (Extremely fast Python package installer and resolver)

---

## 📋 Prerequisites

- **Python**: `>= 3.13` (managed via `uv` or manually)
- **Gemini API Key**: Obtain a key from the [Google AI Studio](https://aistudio.google.com/).

---

## ⚙️ Installation & Setup

This project uses `uv` for lightning-fast and reliable environment management.

1. **Clone the repository** (or navigate to your project directory):
   ```bash
   cd Research_Agent
   ```

2. **Configure Environment Variables**:
   Create a `.env` file in the root directory and add your Gemini API Key:
   ```env
   GEMINI_API_KEY="your_actual_gemini_api_key_here"
   ```

3. **Install Dependencies**:
   Install all required packages and create the virtual environment:
   ```bash
   uv sync
   ```

---

## 🏃 Running the Application

To start the Streamlit web server, run the following command:

```bash
uv run streamlit run main.py
```

Once loaded, the terminal will display a local URL (usually `http://localhost:8501`). Open this address in your web browser.

---

## 💡 How to Use

1. **Enter a Topic**: Use the sidebar to enter a custom research topic, or select from one of the pre-configured example topics.
2. **Start Research**: Click **Start Research**.
3. **Monitor Progress**:
   - In the **Research Process** tab, you can watch the agents hand off tasks to one another.
   - View the generated **Research Plan** and watch the **Collected Facts** stack up in real time.
4. **Read & Export**:
   - Once research is completed, head over to the **Report** tab.
   - Explore the automatically generated report outline, key metrics, full report text, and sources.
   - Click **Download Report** at the bottom of the page to download the markdown report directly to your system.
