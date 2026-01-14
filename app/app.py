import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]  
sys.path.append(str(ROOT_DIR))


import streamlit as st
import pandas as pd

from src.data.preprocess import load_and_clean_data
from src.utils.text_cleaning import clean_tags
from src.features.vectorizer import build_tfidf
from src.models.recommender import ContentRecommender


@st.cache_data
def load_data():
    df = load_and_clean_data("data/raw/games.csv")
    df["Tags_clean"] = df["Tags"].apply(clean_tags)
    return df

@st.cache_resource
def load_model(df):
    tfidf, tfidf_matrix = build_tfidf(df["Tags_clean"])
    recommender = ContentRecommender(df, tfidf_matrix, tfidf)
    return recommender


st.title("🎮 PC Game Recommendation System")

df = load_data()
recommender = load_model(df)

game_options = dict(zip(df["Name"], df["AppID"]))

selected_games = st.multiselect(
    "Select games you enjoyed:",
    options=list(game_options.keys())
)

max_price = st.slider(
    "Maximum price ($)",
    min_value=0,
    max_value=200,
    value=60
)

top_n = st.slider(
    "Number of recommendations",
    min_value=5,
    max_value=20,
    value=10
)


if st.button("Get Recommendations"):
    if not selected_games:
        st.warning("Please select at least one game.")
    else:
        liked_app_ids = [game_options[g] for g in selected_games]

        recs = recommender.recommend(
            liked_app_ids,
            top_n=top_n,
            max_price=max_price
        )

        st.subheader("Recommended Games")

        for _, row in recs.iterrows():
            game_idx = recommender.game_indices[row["AppID"]]
            user_vector = recommender.build_user_profile(liked_app_ids)

            explanation = recommender.explain(
                game_idx,
                user_vector
            )

            st.markdown(f"### 🎮 {row['Name']}")
            st.write(f"💲 Price: ${row['Price']}")
            st.write(f"👍 {row['Positive']} | 👎 {row['Negative']}")
            if explanation.size>0:
                st.write("🔍 Similar tags:", ", ".join(explanation))
            st.divider()
