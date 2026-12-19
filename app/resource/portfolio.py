import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class Portfolio:
    def __init__(self, file_path="app/resource/my_portfolio.csv"):
        self.file_path = file_path
        self.data = pd.read_csv(file_path)
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = None

    def load_portfolio(self):
        if self.tfidf_matrix is None:
            self.tfidf_matrix = self.vectorizer.fit_transform(self.data["Techstack"].fillna(""))

    def query_links(self, skills):
        if not skills:
            return []
        self.load_portfolio()
        query_text = " ".join(skills) if isinstance(skills, list) else str(skills)
        query_vec = self.vectorizer.transform([query_text])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        top_indices = scores.argsort()[::-1][:2]
        return [[{"links": self.data.iloc[i]["Links"]}] for i in top_indices if scores[i] > 0]
