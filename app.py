
import streamlit as st
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Movie Recommender", page_icon="🎬")

st.title("🎬 Movie Recommendation System")
st.write("Select a movie to discover similar movies.")

@st.cache_data
def load_data():
    df = pd.read_csv("tmdb_5000_movies.csv")
    df = df[['original_title', 'overview']].copy()
    df['overview'] = df['overview'].fillna('')
    df['clean_text'] = (
        df['overview'].str.lower()
        .str.replace(r'[^a-zA-Z\s]', ' ', regex=True)
        .str.replace(r'\s+', ' ', regex=True)
        .str.strip()
    )
    return df

@st.cache_resource
def build_model(texts):
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words='english'
    )
    matrix = vectorizer.fit_transform(texts)
    return matrix

movies = load_data()
tfidf_matrix = build_model(movies['clean_text'])

def recommend(movie_title, top_n=5):
    matches = movies.index[
        movies['original_title'].str.lower() == movie_title.lower()
    ]

    if len(matches) == 0:
        return pd.DataFrame()

    movie_index = matches[0]

    scores = cosine_similarity(
        tfidf_matrix[movie_index], tfidf_matrix
    ).flatten()

    ranked = scores.argsort()[::-1]
    ranked = [i for i in ranked if i != movie_index][:top_n]

    result = movies.iloc[ranked][
        ['original_title', 'overview']
    ].copy()

    result['Similarity Score'] = scores[ranked]
    return result

movie_list = sorted(movies['original_title'].drop_duplicates())

selected_movie = st.selectbox(
    "Select a Movie",
    movie_list
)

if st.button("Get Recommendations"):
    recommendations = recommend(selected_movie)

    st.subheader("Recommended Movies")

    if not recommendations.empty:
        st.dataframe(recommendations, use_container_width=True)
    else:
        st.warning("No recommendations found.")
