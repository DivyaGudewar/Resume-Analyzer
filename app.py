from flask import Flask, render_template, request, send_file
import os
import pandas as pd
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import io

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ✅ Extract text from PDF
def extract_text_from_pdf(pdf_path):
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
    except Exception as e:
        return ""

# ✅ Extract name and email
def extract_name_email(text):
    import re
    name_line = text.split("\n")[0] if text else "Unknown"
    email_match = re.search(r"[\w\.-]+@[\w\.-]+", text)
    email = email_match.group(0) if email_match else "Not Found"
    return name_line.strip(), email

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    jd = request.form["jd"]
    required_skills = [s.strip().lower() for s in request.form["skills"].split(",")]
    uploaded_files = request.files.getlist("resumes")

    data = []
    for file in uploaded_files:
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(file_path)
        resume_text = extract_text_from_pdf(file_path).lower()

        # ✅ Extract name and email
        name, email = extract_name_email(resume_text)

        # ✅ Match skills
        matched_skills = [skill for skill in required_skills if skill in resume_text]
        skill_score = len(matched_skills) / len(required_skills) if required_skills else 0

        # ✅ Text similarity
        tfidf = TfidfVectorizer().fit_transform([jd.lower(), resume_text])
        similarity_score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]

        final_score = (skill_score + similarity_score) / 2
        data.append({
            "Name": name,
            "Email": email,
            "File": file.filename,
            "Matched_Skills": ", ".join(matched_skills),
            "Skill_Score": round(skill_score * 100, 2),
            "Similarity_Score": round(similarity_score * 100, 2),
            "Final_Score": round(final_score * 100, 2)
        })

    df = pd.DataFrame(data)
    df = df.sort_values(by="Final_Score", ascending=False)

    csv_stream = io.StringIO()
    df.to_csv(csv_stream, index=False)
    csv_data = csv_stream.getvalue()

    return render_template("results.html", tables=df.to_dict(orient="records"), csv_data=csv_data)


@app.route("/download", methods=["GET", "POST"])
def download():

    csv_data = request.form["csv_data"]
    file_path = os.path.join(UPLOAD_FOLDER, "results.csv")
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(csv_data)
    return send_file(file_path, as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
