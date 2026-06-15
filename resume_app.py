
import streamlit as st
import PyPDF2
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("Resume Screening System")

uploaded_file = st.file_uploader(
    "Upload Resume PDF",
    type=["pdf"]
)

job_description = st.text_area(
    "Enter Job Description"
)

if uploaded_file and job_description:

    reader = PyPDF2.PdfReader(uploaded_file)

    text = ""

    for page in reader.pages:
        text += page.extract_text()

    cleaned_text = re.sub(
        r'[^a-zA-Z ]',
        ' ',
        text
    ).lower()

    documents = [
        cleaned_text,
        job_description.lower()
    ]

    tfidf = TfidfVectorizer()

    tfidf_matrix = tfidf.fit_transform(documents)

    similarity = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[1:2]
    )

    percentage = similarity[0][0] * 100

    st.success(
        f"Match Percentage: {percentage:.2f}%"
    )
