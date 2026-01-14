import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class ContentRecommender:
    def __init__(self, df, tfidf_matrix, vectorizer):
        self.df = df
        self.tfidf_matrix = tfidf_matrix
        self.vectorizer = vectorizer
        self.game_indices = dict(zip(df["AppID"], df.index))

    def build_user_profile(self, app_ids):
        indices = [self.game_indices[a] for a in app_ids if a in self.game_indices]
        if not indices:
            raise ValueError("No valid games provided.")
        return self.tfidf_matrix[indices].mean(axis=0).A1

    def recommend(self, liked_app_ids, top_n=10, max_price=200):
        user_vector = self.build_user_profile(liked_app_ids)

        similarities = cosine_similarity(
            user_vector.reshape(1, -1),
            self.tfidf_matrix
        ).flatten()

        liked_idx = [self.game_indices[a] for a in liked_app_ids if a in self.game_indices]
        similarities[liked_idx] = -1

        price_mask = self.df["Price"] <= max_price
        similarities[~price_mask.values] = -1

        top_idx = similarities.argsort()[::-1][:top_n]

        return self.df.iloc[top_idx][
            ["AppID", "Name", "Price", "Positive", "Negative"]
        ]

    def explain(self, game_idx, user_vector, top_k=5):
        feature_names = self.vectorizer.get_feature_names_out()
        game_vector = self.tfidf_matrix[game_idx].toarray().flatten()
        contribution = game_vector * user_vector

        if contribution.sum() == 0:
            return []

        top_features = contribution.argsort()[::-1][:top_k]
        return feature_names[top_features]
