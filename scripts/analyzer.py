import re
import os
from PyPDF2 import PdfReader
import docx
from sentence_transformers import SentenceTransformer, util

# Load pre-trained BERT model
model = SentenceTransformer("all-MiniLM-L6-v2")  # fast & accurate

# Predefined skill keywords (expandable)
SKILL_KEYWORDS = [
    "python", "java", "c++", "javascript", "html", "css",
    "machine learning", "deep learning", "nlp", "natural language processing",
    "artificial intelligence", "data science", "sql", "mongodb",
    "django", "flask", "react", "tensorflow", "pytorch", "keras",
    "excel", "communication", "leadership"
]

def clean_text(text):
    """Basic text cleaning"""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return text

def extract_skills(text):
    """Extract skills by keyword matching"""
    extracted = set()
    for skill in SKILL_KEYWORDS:
        if skill in text:
            extracted.add(skill)
    return list(extracted)

def read_file(file_path):
    """Read text from txt, pdf, or docx"""
    ext = os.path.splitext(file_path)[1].lower()
    text = ""

    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

    elif ext == ".pdf":
        reader = PdfReader(file_path)
        for page in reader.pages:
            if page.extract_text():
                text += page.extract_text() + " "

    elif ext == ".docx":
        doc = docx.Document(file_path)
        for para in doc.paragraphs:
            text += para.text + " "

    return text

def analyze_resume(file_path):
    """Read resume text and extract info"""
    raw_text = read_file(file_path)
    clean = clean_text(raw_text)

    skills = extract_skills(clean)

    return {
        "Filename": os.path.basename(file_path),
        "Skills": skills,
        "Raw Text": clean[:500]  # first 500 chars for debug
    }

def calculate_match_score(resume_skills, jd_skills, threshold=0.7):
    """Compare resume skills with JD skills using BERT embeddings"""
    matched = set()

    if not jd_skills or not resume_skills:
        return 0, []

    # Encode all skills
    jd_embeddings = model.encode(jd_skills, convert_to_tensor=True)
    resume_embeddings = model.encode(resume_skills, convert_to_tensor=True)

    # Compute cosine similarity
    similarity_matrix = util.cos_sim(jd_embeddings, resume_embeddings)

    for i, jd in enumerate(jd_skills):
        for j, rs in enumerate(resume_skills):
            if similarity_matrix[i][j] >= threshold:
                matched.add(rs)

    score = (len(matched) / len(jd_skills)) * 100
    return round(score, 2), list(matched)
