from sklearn.feature_extraction.text import TfidfVectorizer

def custom_tokenizer(text):
    return text.split()

def build_tfidf(corpus):
    tfidf = TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        tokenizer=custom_tokenizer,
        token_pattern=None
    )
    matrix = tfidf.fit_transform(corpus)
    return tfidf, matrix
