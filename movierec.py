import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 Movie Recommendation System")
st.write("Find movies similar to your favorite movie.")


@st.cache_data
def load_data():
    movies = pd.read_csv("Movies.csv")

    # Detect title column automatically
    title_column = None
    possible_title_columns = ["title", "movie", "movie_title", "name"]

    for col in movies.columns:
        if col.lower() in possible_title_columns:
            title_column = col
            break

    if title_column is None:
        title_column = movies.columns[0]

    # Combine all text columns except title
    text_columns = []
    for col in movies.columns:
        if col != title_column and movies[col].dtype == object:
            text_columns.append(col)

    movies["combined_features"] = ""

    for col in text_columns:
        movies["combined_features"] += movies[col].fillna("").astype(str) + " "

    movies[title_column] = movies[title_column].fillna("").astype(str)
    movies["combined_features"] = movies["combined_features"].fillna("")

    vectorizer = CountVectorizer(stop_words="english")
    feature_matrix = vectorizer.fit_transform(movies["combined_features"])

    similarity = cosine_similarity(feature_matrix)

    return movies, title_column, similarity


movies, title_column, similarity = load_data()


movie_list = sorted(movies[title_column].dropna().unique())

selected_movie = st.selectbox(
    "Select a movie:",
    movie_list
)

num_recommendations = st.slider(
    "Number of recommendations",
    min_value=1,
    max_value=10,
    value=5
)


def recommend(movie_name, num_recommendations=5):
    movie_name = movie_name.strip().lower()
    matched_index = None

    # Exact match
    for i, title in enumerate(movies[title_column]):
        if str(title).strip().lower() == movie_name:
            matched_index = i
            break

    # Partial match
    if matched_index is None:
        for i, title in enumerate(movies[title_column]):
            if movie_name in str(title).strip().lower():
                matched_index = i
                break

    if matched_index is None:
        return []

    similarity_scores = list(enumerate(similarity[matched_index]))
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

    recommendations = []

    for idx, score in similarity_scores:
        if idx == matched_index:
            continue

        movie_title = movies.iloc[idx][title_column]
        recommendations.append(movie_title)

        if len(recommendations) >= num_recommendations:
            break

    return recommendations


if st.button("Recommend Movies"):
    recommendations = recommend(selected_movie, num_recommendations)

    if recommendations:
        st.subheader(f"Movies similar to '{selected_movie}'")

        for i, movie in enumerate(recommendations, start=1):
            st.write(f"{i}. {movie}")
    else:
        st.error("Movie not found in dataset.")