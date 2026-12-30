import streamlit as st
import sqlite3
import os
import requests
import re
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Small hand-written sample data (not O*NET)
CAREERS = {
    "Data Analyst": ["python", "sql", "excel", "statistics", "data visualization"],
    "Machine Learning Engineer": ["python", "machine learning", "statistics", "deep learning", "sql"],
    "Web Developer": ["html", "css", "javascript", "react", "git"],
    "Backend Developer": ["python", "java", "sql", "api design", "git"],
    "Cyber Security Analyst": ["networking", "linux", "security", "python", "cryptography"],
    "Cloud Engineer": ["linux", "networking", "aws", "docker", "git"],
    "Data Engineer": ["python", "sql", "etl", "spark", "aws"],
    "AI Engineer": ["python", "machine learning", "llm", "rag", "api design"],
    "DevOps Engineer": ["linux", "git", "docker", "kubernetes", "ci/cd"],
    "Mobile App Developer": ["java", "kotlin", "android", "api design", "git"],
    "UI/UX Designer": ["figma", "user research", "wireframing", "prototyping", "css"],
    "Software Tester": ["testing", "selenium", "python", "sql", "git"],
}
RESOURCES = {
    "etl": "https://airflow.apache.org/docs/", "spark": "https://spark.apache.org/docs/latest/",
    "llm": "https://huggingface.co/learn", "rag": "https://python.langchain.com/docs/",
    "kubernetes": "https://kubernetes.io/docs/tutorials/", "ci/cd": "https://docs.github.com/actions",
    "kotlin": "https://kotlinlang.org/docs/home.html", "android": "https://developer.android.com/courses",
    "figma": "https://help.figma.com/", "user research": "https://www.nngroup.com/articles/",
    "wireframing": "https://www.figma.com/resource-library/", "prototyping": "https://www.interaction-design.org/",
    "testing": "https://www.istqb.org/", "selenium": "https://www.selenium.dev/documentation/",
    "python": "https://docs.python.org/3/tutorial/", "sql": "https://www.w3schools.com/sql/",
    "excel": "https://support.microsoft.com/excel", "statistics": "https://www.khanacademy.org/math/statistics-probability",
    "data visualization": "https://matplotlib.org/stable/tutorials/", "machine learning": "https://scikit-learn.org/stable/tutorial/",
    "deep learning": "https://pytorch.org/tutorials/", "html": "https://developer.mozilla.org/docs/Web/HTML",
    "css": "https://developer.mozilla.org/docs/Web/CSS", "javascript": "https://javascript.info/",
    "react": "https://react.dev/learn", "git": "https://git-scm.com/book", "java": "https://dev.java/learn/",
    "api design": "https://restfulapi.net/", "networking": "https://www.netacad.com/", "linux": "https://linuxjourney.com/",
    "security": "https://owasp.org/www-project-top-ten/", "cryptography": "https://www.khanacademy.org/computing/computer-science/cryptography",
    "aws": "https://aws.amazon.com/training/", "docker": "https://docs.docker.com/get-started/",
}

st.title("AI-Powered Career Guidance Chatbot")
st.caption("Enter your profile to get career paths, skills and resources")
education = st.text_input("Education", placeholder="B.Tech CSE, 4th year")
skills = st.text_input("Skills (comma separated)", placeholder="python, sql")
interests = st.text_input("Interests / goal", placeholder="data, statistics")
resume = st.file_uploader("Or upload your resume to detect skills (PDF or TXT)", type=["pdf", "txt"])
found = []
if resume:
    try:
        if resume.name.lower().endswith(".pdf"):
            text = " ".join(page.extract_text() or "" for page in PdfReader(resume).pages)
        else:
            text = resume.read().decode("utf-8", errors="ignore")
        found = [k for k in RESOURCES if re.search(r"(?<![a-z])" + re.escape(k) + r"(?![a-z])", text.lower())]
        st.info("Skills found in resume: " + (", ".join(found) or "none"))
    except Exception:
        st.error("Could not read this file.")

consent = st.checkbox("Save my profile (consent)")
db = sqlite3.connect("profiles.db")
db.execute("create table if not exists history(education text, skills text, interests text, top_career text)")

if st.button("Get guidance"):
    have = {s.strip().lower() for s in skills.split(",") if s.strip()} | set(found)
    if not have and not interests.strip():
        st.warning("Please type your skills or interests, or upload a resume.")
        st.stop()
    docs = [name + " " + " ".join(req) for name, req in CAREERS.items()]
    vec = TfidfVectorizer()
    matrix = vec.fit_transform(docs)
    scores = cosine_similarity(vec.transform([" ".join(have) + " " + interests]), matrix)[0]
    ranked = sorted(zip(CAREERS, scores), key=lambda x: -x[1])[:3]
    if ranked[0][1] == 0:
        st.warning("No match found. Add more skills or interests.")
    else:
        if consent:
            db.execute("insert into history values (?,?,?,?)", (education, skills, interests, ranked[0][0]))
            db.commit()
        top = ranked[0][0]
        st.subheader(f"Skill gap: {top}")
        matched = sum(s in have for s in CAREERS[top])
        st.bar_chart({"Skills": ["You have", "To learn"], "Count": [matched, len(CAREERS[top]) - matched]}, x="Skills", y="Count")
        st.subheader(f"Learning roadmap: {top}")
        for n, s in enumerate([s for s in CAREERS[top] if s not in have], 1):
            st.markdown(f"Step {n}: learn **{s}** ([resource]({RESOURCES[s]}))")
        report = f"Education: {education}\nSkills: {', '.join(sorted(have))}\nInterests: {interests}\n\n"
        for name, score in ranked:
            if score > 0:
                report += f"{name} ({score:.0%})\n" + "".join(f"  Learn {x}: {RESOURCES[x]}\n" for x in CAREERS[name] if x not in have)
        st.download_button("Download my career report", report, "career_report.txt")
        for name, score in ranked:
            if score == 0:
                continue
            st.subheader(f"{name} (similarity {score:.0%})")
            st.write("**You have:** " + (", ".join(s for s in CAREERS[name] if s in have) or "none yet"))
            st.write("**Skills to learn:**")
            for s in CAREERS[name]:
                if s not in have:
                    st.markdown(f"- {s}: [resource]({RESOURCES[s]})")

# ---------- RAG: retrieve career records, then let the LLM answer from them ----------
def retrieve(question, k=2):
    docs = [name + " " + " ".join(req) for name, req in CAREERS.items()]
    vec = TfidfVectorizer(stop_words="english")
    scores = cosine_similarity(vec.fit(docs + [question]).transform([question]), vec.transform(docs))[0]
    ranked = sorted(zip(CAREERS, scores), key=lambda x: -x[1])[:k]
    return [f"{n}: needs {', '.join(CAREERS[n])}. Resources: " + ", ".join(RESOURCES[s] for s in CAREERS[n])
            for n, score in ranked if score > 0]


def ask_llm(question, context):
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
        json={"model": os.getenv("LLM_MODEL", "claude-haiku-5-5"), "max_tokens": 1000,
              "system": "You are a career guide. Answer only from the given context. If it is not there, say so.",
              "messages": [{"role": "user", "content": "Context:\n" + "\n".join(context) + "\n\nQuestion: " + question}]},
        timeout=60)
    r.raise_for_status()
    return "".join(b.get("text", "") for b in r.json()["content"])


st.divider()
st.subheader("Ask the career chatbot (RAG)")
question = st.text_input("Your question", placeholder="What should I learn for cloud and docker?")
if st.button("Ask") and question:
    context = retrieve(question) or retrieve(" ".join([skills, interests, *found]))
    if not context:
        st.warning("Mention a skill or career in your question, or fill your profile above.")
    else:
        st.write("**Retrieved context:**")
        for c in context:
            st.info(c)
        try:
            answer = ask_llm(question, context)
            if answer:
                st.write("**LLM answer:**")
                st.write(answer)
            else:
                st.warning("LLM not connected: set ANTHROPIC_API_KEY to get an AI answer.")
        except requests.RequestException as e:
            st.error(f"LLM request failed: {e}")

rows = db.execute("select * from history order by rowid desc limit 5").fetchall()
if rows:
    st.divider()
    st.subheader("Saved history")
    st.table([dict(zip(["Education", "Skills", "Interests", "Top career"], r)) for r in rows])
