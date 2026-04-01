import json
import base64
import PyPDF2
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END
from typing import TypedDict
import io
import os

# Use environment variable (IMPORTANT)
import os
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    groq_api_key=GROQ_API_KEY
)

# ---------------- PDF extraction ----------------
def extract_text_from_pdf(file_bytes):
    reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

# ---------------- Graph State ----------------
class CareerState(TypedDict):
    resume: str
    profile_analysis: str
    skill_gaps: str
    career_paths: str
    internships: str
    courses: str

# ---------------- Agents ----------------
def profile_analyzer(state):
    prompt = f"""
    Analyze this resume and extract:
    Skills, Interests, Education, Projects, Experience

    Resume:
    {state["resume"]}
    """
    res = llm.invoke(prompt)
    return {"profile_analysis": res.content}

def skill_gap_analyzer(state):
    res = llm.invoke(f"Find skill gaps:\n{state['profile_analysis']}")
    return {"skill_gaps": res.content}

def career_recommender(state):
    res = llm.invoke(f"Suggest 3 careers:\n{state['profile_analysis']}")
    return {"career_paths": res.content}

def internship_finder(state):
    res = llm.invoke(f"Suggest internships:\n{state['career_paths']}")
    return {"internships": res.content}

def course_recommender(state):
    res = llm.invoke(f"Suggest courses:\n{state['skill_gaps']}")
    return {"courses": res.content}

# ---------------- Graph ----------------
def build_graph():
    graph = StateGraph(CareerState)

    graph.add_node("profile", profile_analyzer)
    graph.add_node("skill", skill_gap_analyzer)
    graph.add_node("career", career_recommender)
    graph.add_node("intern", internship_finder)
    graph.add_node("course", course_recommender)

    graph.set_entry_point("profile")

    graph.add_edge("profile", "skill")
    graph.add_edge("profile", "career")
    graph.add_edge("skill", "course")
    graph.add_edge("career", "intern")

    graph.add_edge("course", END)
    graph.add_edge("intern", END)

    return graph.compile()

# ---------------- Vercel handler ----------------
def handler(request):
    try:
        body = json.loads(request.body)

        # Expect base64 PDF
        pdf_base64 = body.get("file")
        file_bytes = base64.b64decode(pdf_base64)

        resume_text = extract_text_from_pdf(file_bytes)

        graph = build_graph()

        result = graph.invoke({
            "resume": resume_text
        })

        return {
            "statusCode": 200,
            "body": json.dumps(result)
        }

    except Exception as e:
        return {
            "statusCode": 500,
            "body": str(e)
        }