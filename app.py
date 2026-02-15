from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

def calculate_similarity(resume, job_desc):
    documents = [resume, job_desc]

    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(documents)

    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])

    score = similarity[0][0] * 100
    return round(score, 2)

@app.route("/", methods=["GET", "POST"])
def index():
    score = None
    result = ""

    if request.method == "POST":
        resume = request.form["resume"]
        job_desc = request.form["job_desc"]

        score = calculate_similarity(resume, job_desc)

        if score > 60:
            result = "Highly Suitable"
        elif score > 30:
            result = "Moderately Suitable"
        else:
            result = "Not Suitable"

    return render_template("index.html", score=score, result=result)

if __name__ == "__main__":
    app.run(debug=True)
