# 🎮 PC Game Recommendation System (V1)

## 📌 Project Overview

This project is an **end-to-end data project** aiming to recommend PC video games based on game similarity and user preferences. Going from raw data ingestion, testing and cleaning to machine learning modeling via scikit-learn and interactive deployment using **Streamlit**, it covers the **entire data pipeline**, .

The goal of this project is twofold:

* Build a **solid portfolio project** that showcases my skills in ML practices and data handling.
* Lay strong foundations for more advanced ideas and futures (real-time data, user profiles, cloud deployment)

This repository corresponds to **Version 1 (V1)** of the project: a very basic but functional, content-based recommendation system using static data.

---

## 🚀 Features (V1)

### ✅ Data Pipeline

* Steam games dataset [Kaggle](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset)  (You'll have to downloaded manually the csv files and name it games)

* Data cleaning and preprocessing
* Feature engineering (reviews, price filtering, tags normalization)

### ✅ Recommendation Engine

* **Content-based recommendation system**
* TF-IDF vectorization on game tags
* Cosine similarity for game-to-game similarity
* User profile construction based on liked games

### ✅ Explainability

* Displays **shared tags** explaining *why* a game is recommended based on tags

### ✅ Interactive Application

* Streamlit web interface
* Game recommendation based on:

  * User-selected games
  * Price constraints
* Clean modular architecture

---

## 🧠 How the Recommendation Works

1. Game tags are cleaned and normalized (compound tags preserved, e.g. `world-war-ii`, `action`, `souls-like`)
2. Tags are vectorized using **TF-IDF**
3. Similarity between games is computed using **cosine similarity**
4. A user profile is created by averaging vectors of liked games
5. The system recommends the most similar unseen games

---

## 🗂️ Project Structure

```
PC_recommendation/
│
├── app/
│   └── app.py               # Streamlit application
│
├── data/
│   └── games.csv            # Steam games dataset that you manually downloaded
│
├── src/
│   ├── preprocessing.py     # Data cleaning & feature engineering
│   ├── vectorizer.py        # TF-IDF vectorization
│   ├── recommender.py       # Recommendation logic
│   └── explain.py           # Recommendation explainability
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🛠️ Tech Stack

* **Python**
* **Pandas / NumPy** – data manipulation
* **Scikit-learn** – TF-IDF & cosine similarity
* **Streamlit** – web application
* **VS Code** – development environment

---

## ▶️ How to Run the Project

### 1️⃣ Clone the repository

```bash
git clone <repo_url>
cd PC_recommendation
```

### 2️⃣ Create and activate a virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run the Streamlit app

```bash
streamlit run app/app.py
```

---

## ⚠️ Known Limitations (V1)

* Dataset manually downloaded for it to work
* Static dataset (no real-time price or review updates)
* Steam-only data
* Recommendations only based of tags
* No collaborative filtering yet

These limitations are intentional and addressed in future versions.

---

## 🔮 Roadmap (V2 and Beyond)

Planned improvements:

* Search by game name
* Popular games & more statistics of games
* Game images and improved UI
* User profiles via Steam ID (API)
* Hybrid recommendation (content + collaborative filtering)
* Scrapping or using API of others platforms (Epic Games, GOG, Xbox Game Pass,...)
* Critic sites for better recommandation (MetaCritic, OpenCritic,...)
* Docker & cloud deployment

---

## 📄 Dataset Source

* Steam Games Dataset (Kaggle)
* Ideas of scrapping Steal based on: [https://github.com/FronkonGames/Steam-Games-Scraper](https://github.com/FronkonGames/Steam-Games-Scraper)

---

## 👤 Author

**[Louis-Marie KB]**
Master's Degree in Data Science

This project is part of a personal initiative to refresh and strengthen practical data science and ML skills.

---

⭐ If you find this project interesting, feel free to star the repository!
