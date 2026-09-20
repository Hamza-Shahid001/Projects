import os
import uuid
import asyncio
import streamlit as st
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI
from openai import AsyncOpenAI
from agents import OpenAIProvider
from agents import (
    Agent, 
    Runner, 
    function_tool,
    WebSearchTool, 
    handoff, 
    trace,
    RunConfig,
    OpenAIChatCompletionsModel,
    AsyncOpenAI,
    set_default_openai_client,
)

from pydantic import BaseModel

# Load environment variables
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Set up page configuration
st.set_page_config(
    page_title="OpenAI Researcher Agent",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# App title and description
st.title("📰 Researcher Agent")
st.subheader("Powered by OpenAI Agents SDK")
st.markdown("""
This app demonstrates the power of OpenAI's Agents SDK by creating a multi-agent system 
that researches news topics and generates comprehensive research reports.
""")

# Define data models
class ResearchPlan(BaseModel):
    topic: str
    search_queries: list[str]
    focus_areas: list[str]

class ResearchReport(BaseModel):
    title: str
    outline: list[str]
    report: str
    sources: list[str]
    word_count: int

# Custom tool for saving facts found during research
@function_tool
def save_important_fact(fact: str, source: str = None) -> str:
    """Save an important fact discovered during research.
    
    Args:
        fact: The important fact to save
        source: Optional source of the fact
    
    Returns:
        Confirmation message
    """
    if "collected_facts" not in st.session_state:
        st.session_state.collected_facts = []
    
    st.session_state.collected_facts.append({
        "fact": fact,
        "source": source or "Not specified",
        "timestamp": datetime.now().strftime("%H:%M:%S")
    })
    
    return f"Fact saved: {fact}"

# Define the agents
research_agent = Agent(
    name="Research Agent",
    instructions="You are a research assistant. Given a search term, you search the web for that term and produce a concise summary of the results. The summary must be 2-3 paragraphs and less than 300 words. Capture the main points. Write succinctly, no need to have complete sentences or good grammar. This will be consumed by someone synthesizing a report, so it's vital you capture the essence and ignore any fluff. Do not include any additional commentary other than the summary itself.",
    model="gemini-2.5-flash",
    tools=[
        save_important_fact,
        WebSearchTool()
    ],
)

editor_agent = Agent(
    name="Editor Agent",
    handoff_description="A senior researcher who writes comprehensive research reports",
    instructions="You are a senior researcher tasked with writing a cohesive report for a research query. You will be provided with the original query, and some initial research done by a research assistant.\n"
    "You should first come up with an outline for the report that describes the structure and flow of the report. Then, generate the report and return that as your final output.\n"
    "The final output should be in markdown format, and it should be lengthy and detailed. Aim for 5-10 pages of content, at least 1000 words.",
    model="gemini-2.5-flash",
    output_type=ResearchReport,
)

triage_agent = Agent(
    name="Triage Agent",
    instructions="""You are the coordinator of this research operation. Your job is to:
    1. Understand the user's research topic
    2. Create a research plan with the following elements:
       - topic: A clear statement of the research topic
       - search_queries: A list of 3-5 specific search queries that will help gather information
       - focus_areas: A list of 3-5 key aspects of the topic to investigate
    3. Hand off to the Research Agent to collect information
    4. After research is complete, hand off to the Editor Agent who will write a comprehensive report
    
    Make sure to return your plan in the expected structured format with topic, search_queries, and focus_areas.
    """,
    handoffs=[
        handoff(research_agent),
        handoff(editor_agent)
    ],
    model="gemini-2.5-flash",
)


external_client = AsyncOpenAI(
    api_key= GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta"
)

model_provider = OpenAIProvider(
    use_responses_websocket=True
)

set_default_openai_client(external_client)


model_provider = external_client
model = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",
    openai_client = external_client,
    
)

config = RunConfig(
    model=model,
    model_provider=model_provider,
    tracing_disabled=True
)

research_agent.model = model
editor_agent.model = model
triage_agent.model = model

# Initialize session state for storing results
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = str(uuid.uuid4().hex[:16])
if "collected_facts" not in st.session_state:
    st.session_state.collected_facts = []
if "research_done" not in st.session_state:
    st.session_state.research_done = False
if "report_result" not in st.session_state:
    st.session_state.report_result = None
if "research_topic" not in st.session_state:
    st.session_state.research_topic = ""
if "start_research_trigger" not in st.session_state:
    st.session_state.start_research_trigger = False
if "research_logs" not in st.session_state:
    st.session_state.research_logs = []

# Create sidebar for input and controls
with st.sidebar:
    st.header("Research Topic")
    user_topic = st.text_input(
        "Enter a topic to research:",
        value=st.session_state.research_topic
    )
    
    start_button = st.button("Start Research", type="primary", disabled=not user_topic)
    
    # Check if a programmatic start is triggered
    if st.session_state.start_research_trigger:
        st.session_state.start_research_trigger = False
        start_button = True
        
    st.divider()
    st.subheader("Example Topics")
    example_topics = [
        "Impact of AI on the job market in the next 10 years?",
        "Future of remote work?",
        "Current state of renewable energy adoption worldwide?",
        "Most effective strategies for combating climate change?",
        "Future of space exploration and colonization?",
        "Best off-the-beaten-path destinations in India for a first-time solo traveler?"
    ]
    
    for topic in example_topics:
        if st.button(topic):
            st.session_state.research_topic = topic
            st.session_state.start_research_trigger = True
            st.rerun()
    
    # Update state if user typed a new topic
    if user_topic != st.session_state.research_topic:
        st.session_state.research_topic = user_topic

# Main content area with two tabs
tab1, tab2 = st.tabs(["Research Process", "Report"])

# Main research function
async def run_research(topic, message_container):
    # Reset state for new research
    st.session_state.collected_facts = []
    st.session_state.research_done = False
    st.session_state.report_result = None
    st.session_state.research_logs = []
    st.session_state.research_topic = topic
    
    # Helper to add logs to session state and render in real-time
    def log_step(log_type, content):
        st.session_state.research_logs.append({"type": log_type, "content": content})
        with message_container:
            if log_type == "text":
                st.write(content)
            elif log_type == "json":
                st.json(content)
            elif log_type == "info":
                st.info(content)
            elif log_type == "markdown":
                st.markdown(content)
            elif log_type == "error":
                st.error(content)
            elif log_type == "warning":
                st.warning(content)
        
    # Create error handling container
    error_container = st.empty()
        
    # Create a trace for the entire workflow
    with trace("News Research", group_id=st.session_state.conversation_id):
        # Start with the triage agent
        log_step("text", "🔍 **Triage Agent**: Planning research approach...")
        
        triage_result = await Runner.run(
            triage_agent,
            f"Research this topic thoroughly: {topic}. This research will be used to create a comprehensive research report.",
            # run_config=config
        )
        
        # Check if the result is a ResearchPlan object or a string
        if hasattr(triage_result.final_output, 'topic'):
            research_plan = triage_result.final_output
            plan_display = {
                "topic": research_plan.topic,
                "search_queries": research_plan.search_queries,
                "focus_areas": research_plan.focus_areas
            }
        else:
            # Fallback if we don't get the expected output type
            research_plan = {
                "topic": topic,
                "search_queries": ["Researching " + topic],
                "focus_areas": ["General information about " + topic]
            }
            plan_display = research_plan
        
        log_step("text", "📋 **Research Plan**:")
        log_step("json", plan_display)
        
        # Display facts as they're collected
        fact_placeholder = message_container.empty()
        
        # Check for new facts periodically
        previous_fact_count = 0
        for i in range(15):  # Check more times to allow for more comprehensive research
            current_facts = len(st.session_state.collected_facts)
            if current_facts > previous_fact_count:
                with fact_placeholder.container():
                    st.write("📚 **Collected Facts**:")
                    for fact in st.session_state.collected_facts:
                        st.info(f"**Fact**: {fact['fact']}\n\n**Source**: {fact['source']}")
                previous_fact_count = current_facts
            await asyncio.sleep(1)
        
        # Editor Agent phase
        log_step("text", "📝 **Editor Agent**: Creating comprehensive research report...")
        
        try:
            report_result = await Runner.run(
                editor_agent,
                triage_result.to_input_list(),
                run_config=config
            )
            
            st.session_state.report_result = report_result.final_output
            
            log_step("text", "✅ **Research Complete! Report Generated.**")
            
            # Display the full report in the Research Process tab as well
            if hasattr(report_result.final_output, 'report'):
                full_report = report_result.final_output.report
            else:
                full_report = str(report_result.final_output)
                
            log_step("text", "📄 **Full Report**:")
            log_step("markdown", full_report)
                
        except Exception as e:
            log_step("error", f"Error generating report: {str(e)}")
            # Fallback to display raw agent response
            if hasattr(triage_result, 'new_items'):
                messages = [item for item in triage_result.new_items if hasattr(item, 'content')]
                if messages:
                    raw_content = "\n\n".join([str(m.content) for m in messages if m.content])
                    st.session_state.report_result = raw_content
                    
                    log_step("warning", "⚠️ **Research completed but there was an issue generating the structured report.**")
                    log_step("text", "Raw research results are available in the Report tab.")
    
    st.session_state.research_done = True

# Render the "Research Process" tab content
with tab1:
    message_container = st.container()
    
    # If we are not actively running research but have logs, restore them!
    if not start_button and st.session_state.research_logs:
        with message_container:
            for log in st.session_state.research_logs:
                log_type = log["type"]
                content = log["content"]
                if log_type == "text":
                    st.write(content)
                elif log_type == "json":
                    st.json(content)
                    # Right after the plan JSON, if we have collected facts, render them
                    if st.session_state.collected_facts:
                        st.write("📚 **Collected Facts**:")
                        for fact in st.session_state.collected_facts:
                            st.info(f"**Fact**: {fact['fact']}\n\n**Source**: {fact['source']}")
                elif log_type == "info":
                    st.info(content)
                elif log_type == "markdown":
                    st.markdown(content)
                elif log_type == "error":
                    st.error(content)
                elif log_type == "warning":
                    st.warning(content)

# Run the research when the button is clicked
if start_button:
    with st.spinner(f"Researching: {user_topic}"):
        try:
            asyncio.run(run_research(user_topic, message_container))
        except Exception as e:
            error_msg = f"An error occurred during research: {str(e)}"
            st.error(error_msg)
            st.session_state.research_logs.append({"type": "error", "content": error_msg})
            # Set a basic report result so the user gets something
            st.session_state.report_result = f"# Research on {user_topic}\n\nUnfortunately, an error occurred during the research process. Please try again later or with a different topic.\n\nError details: {str(e)}"
            st.session_state.research_done = True

# Display results in the Report tab
with tab2:
    if st.session_state.research_done and st.session_state.report_result:
        report = st.session_state.report_result
        
        # Debugging: Uncomment to see the type
        # st.write(f"DEBUG: Report type is {type(report)}")
        
        # Handle different possible types of report results
        # To avoid isinstance issues with hot-reloading, we can check by class name or attributes
        if hasattr(report, 'title') and hasattr(report, 'report'):
            # We have a properly structured ResearchReport object
            title = report.title
            
            # Display outline if available
            if hasattr(report, 'outline') and report.outline:
                with st.expander("Report Outline", expanded=True):
                    for i, section in enumerate(report.outline):
                        st.markdown(f"{i+1}. {section}")
            
            # Display word count if available
            if hasattr(report, 'word_count'):
                st.info(f"Word Count: {report.word_count}")
            
            # Display the full report in markdown
            if hasattr(report, 'report'):
                report_content = report.report
                st.markdown(report_content)
            else:
                report_content = str(report)
                st.markdown(report_content)
            
            # Display sources if available
            if hasattr(report, 'sources') and report.sources:
                with st.expander("Sources"):
                    for i, source in enumerate(report.sources):
                        st.markdown(f"{i+1}. {source}")
            
            # Add download button for the report
            st.download_button(
                label="Download Report",
                data=report_content,
                file_name=f"{title.replace(' ', '_')}.md",
                mime="text/markdown"
            )
        else:
            # Handle string or other type of response
            report_content = str(report)
            title = st.session_state.research_topic.title() if st.session_state.research_topic else "Research Report"
            
            st.title(f"{title}")
            st.markdown(report_content)
            
            # Add download button for the report
            st.download_button(
                label="Download Report",
                data=report_content,
                file_name=f"{title.replace(' ', '_')}.md",
                mime="text/markdown"
            )