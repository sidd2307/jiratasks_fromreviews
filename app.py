import streamlit as st
import pandas as pd
import os
import re
import json
from google_play_scraper import Sort, reviews
from crewai import Agent, Task, Crew, LLM
from pydantic import BaseModel
from typing import List

# --- PYDANTIC MODEL (STRICT SCHEMA) ---
class JiraTicket(BaseModel):
    title: str
    description: str
    technical_strategy: str
    moscow_category: str  # Must-have, Should-have, Could-have, Won't-have
    competitor_gap_insight: str # The "Killer Feature" feature gap analysis
    story_points: int
    hours: int
    reach: int
    impact: int
    confidence: float
    acceptance_criteria: List[str]

class JiraBacklog(BaseModel):
    tickets: List[JiraTicket]

# --- UI CONFIG ---
st.set_page_config(page_title="ReviewOps AI", page_icon="📝", layout="wide")

st.markdown("""
    <style>
    .stApp { background-color: #0d1117; color: #c9d1d9; }
    .jira-card { 
        background-color: #161b22; border: 1px solid #30363d; 
        padding: 15px; border-radius: 10px; margin-bottom: 10px;
        border-left: 5px solid #2f81f7;
    }
    .review-box { 
        background-color: #0d1117; border-bottom: 1px solid #30363d; 
        padding: 10px; font-size: 0.9em;
    }
    .section-header { color: #58a6ff; font-weight: bold; margin-top: 10px; }
    </style>
    """, unsafe_allow_html=True)

# --- UTILITIES ---
def get_package_id(url):
    pattern = r"id=([a-zA-Z0-9._]+)"
    match = re.search(pattern, url)
    return match.group(1) if match else url

def scrape_data(package_id, count=40):
    try:
        result, _ = reviews(package_id, lang='en', country='us', sort=Sort.MOST_RELEVANT, count=count)
        return pd.DataFrame(result)
    except Exception as e:
        st.error(f"Scraping Error: {e}")
        return pd.DataFrame()

def knapsack_sprint(df, capacity):
    if df.empty: return df, 0
    # Prioritize by MoSCoW first (Must > Should > Could), then by RICE
    priority_map = {'Must-have': 3, 'Should-have': 2, 'Could-have': 1, 'Won\'t-have': 0}
    df['priority_val'] = df['moscow_category'].map(priority_map)
    df = df.sort_values(by=['priority_val', 'RICE'], ascending=False)
    selected = []
    total_hrs = 0
    for _, row in df.iterrows():
        if total_hrs + row['hours'] <= capacity:
            selected.append(row)
            total_hrs += row['hours']
    return pd.DataFrame(selected), total_hrs

# --- SIDEBAR ---
with st.sidebar:
    st.header("🔑 API Config")
    api_key = st.text_input("Groq API Key", type="password")
    app_url = st.text_input("App URL", placeholder="com.whatsapp")
    comp_url = st.text_input("Competitor URL (Optional)", placeholder="org.telegram.messenger")
    
    st.divider()
    st.header("👥 Team Setup")
    num_devs = st.slider("Devs", 1, 10, 3)
    sprint_weeks = st.slider("Weeks", 1, 4, 2)
    seniority = st.selectbox("Team Mix", ["Junior-heavy", "Balanced", "Senior-heavy"])
    total_capacity = num_devs * sprint_weeks * 35
    
    analyze_btn = st.button("🚀 Run Product Squad", type="primary")

# --- MAIN UI ---
st.title("👨‍💻 ReviewOps AI: Product Squad")

if analyze_btn and api_key and app_url:
    os.environ["GROQ_API_KEY"] = api_key
    pkg_id = get_package_id(app_url)
    comp_pkg_id = get_package_id(comp_url) if comp_url else None
    
    with st.spinner("📥 Extracting voice of customer..."):
        df_raw = scrape_data(pkg_id)
        df_filtered = df_raw[df_raw['content'].str.split().str.len() > 3].head(20)
        reviews_str = "\n".join([f"- {row['content']}" for i, row in df_filtered.iterrows()])
        
        comp_reviews_str = ""
        if comp_pkg_id:
            df_comp = scrape_data(comp_pkg_id, count=20)
            comp_reviews_str = "\n".join([f"- {row['content']}" for i, row in df_comp.iterrows()])

    # --- AGENT CONFIG ---
    llm_config = LLM(model="groq/llama-3.3-70b-versatile", temperature=0.1)

    voc_specialist = Agent(
        role="VOC Specialist",
        goal="Identify recurring user pain points and compare them with competitor feature gaps.",
        backstory="Expert in identifying hidden patterns in customer feedback and competitive benchmarking.",
        llm=llm_config, max_iter=1, max_rpm=5
    )

    tech_architect = Agent(
        role="Technical Architect",
        goal="Generate structured technical tickets using MoSCoW and RICE.",
        backstory=f"Technical lead for a {seniority} team. You convert insights into detailed Jira tickets.",
        llm=llm_config, max_iter=1, max_rpm=5
    )

    # --- TASKS ---
    t1 = Task(
        description=f"Analyze our reviews: {reviews_str}. If provided, compare with competitor reviews: {comp_reviews_str}. Identify 4 themes including competitive feature gaps.",
        expected_output="A summary of 4 key issues and gaps.",
        agent=voc_specialist
    )

    t2 = Task(
        description=(
            "Convert the identified issues into exactly 4 Jira tickets in JSON format. "
            "For each: Title, Description paragraph, 'What to Do' Technical Strategy, "
            "MoSCoW Category (Must-have, Should-have, etc.), Competitor Gap Insight (explain the gap), "
            "Story Points, Dev Hours, Reach, Impact, Confidence, and 3 Acceptance Criteria."
        ),
        expected_output="A JSON object containing a full backlog of tickets that fits the sprint capacity.",
        output_json=JiraBacklog,
        agent=tech_architect
    )

    with st.spinner("🤖 Analyzing real-world data..."):
        crew = Crew(agents=[voc_specialist, tech_architect], tasks=[t1, t2])
        result = crew.kickoff()

    # --- PROCESS REAL OUTPUT ---
    try:
        raw_tickets = result.to_dict().get('tickets', [])
        df_real_tasks = pd.DataFrame(raw_tickets)
        df_real_tasks['RICE'] = (df_real_tasks['reach'] * df_real_tasks['impact'] * df_real_tasks['confidence']) / df_real_tasks['hours']
        
        sprint_df, used_hrs = knapsack_sprint(df_real_tasks, total_capacity)

        tab1, tab2 = st.tabs(["📋 Optimized Sprint", "🔍 Source Reviews"])

        with tab1:
            m1, m2, m3 = st.columns(3)
            m1.metric("Used Capacity", f"{used_hrs} / {total_capacity} hrs")
            m2.metric("Efficiency", f"{int((used_hrs/total_capacity)*100)}%")
            m3.metric("Tickets Selected", len(sprint_df))

            st.divider()

            for _, row in sprint_df.iterrows():
                with st.expander(f"🎫 {row['title']} | {row['moscow_category']}"):
                    st.info(f"🏆 **Competitor Gap Insight:** {row['competitor_gap_insight']}")
                    
                    st.markdown("<div class='section-header'>Description</div>", unsafe_allow_html=True)
                    st.write(row['description'])
                    
                    st.markdown("<div class='section-header'>Technical Strategy (What to Do)</div>", unsafe_allow_html=True)
                    st.write(row['technical_strategy'])
                    
                    st.markdown("<div class='section-header'>Acceptance Criteria</div>", unsafe_allow_html=True)
                    for ac in row['acceptance_criteria']:
                        st.write(f"✅ {ac}")
                    
                    st.divider()
                    st.markdown(f"**RICE:** {row['RICE']:.1f} | **SP:** {row['story_points']} | **Hours:** {row['hours']}")

        with tab2:
            for _, row in df_filtered.iterrows():
                st.markdown(f'<div class="review-box"><b>{row["userName"]}</b>: "{row["content"]}"</div>', unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Parsing Error: {e}")
        st.write("Raw Output:", result.raw)

elif analyze_btn:
    st.warning("Please provide API key and App URL.")