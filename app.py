import streamlit as st
import pdfplumber
from skills import skills_list
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Extract text from PDF
def extract_text(pdf_file):
    text = ""

    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            text += page.extract_text()

    return text.lower()

# Extract skills
def extract_skills(text):
    found_skills = []

    for skill in skills_list:
        if skill.lower() in text:
            found_skills.append(skill)

    return found_skills

# Match percentage
def calculate_match(resume_text, jd_text):
    cv = CountVectorizer()

    matrix = cv.fit_transform([resume_text, jd_text])

    similarity = cosine_similarity(matrix)[0][1]

    return round(similarity * 100, 2)

# Streamlit UI
st.title("AI Resume Analyzer")

uploaded_file = st.file_uploader(
    "Upload Resume (PDF)",
    type=["pdf"]
)

job_description = st.text_area("Paste Job Description")

if uploaded_file is not None:

    resume_text = extract_text(uploaded_file)

    skills = extract_skills(resume_text)

    st.subheader("Extracted Skills")
    st.write(skills)

    if job_description:

        match = calculate_match(
            resume_text,
            job_description.lower()
        )

        st.subheader("Resume Match Percentage")
        st.write(f"{match}%")