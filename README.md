# 🛒 InstaRec: Advanced Market Basket Recommender Engine

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Latest-orange.svg)](https://scikit-learn.org/)

## 🌟 Overview
InstaRec is a professional-grade recommendation system built using the **Instacart Market Basket Analysis** dataset. It demonstrates the application of **Natural Language Processing (NLP)** and **Matrix Factorization** to solve the "Search and Discovery" problem in e-commerce.

This project is designed as a portfolio showcase of end-to-end data science: from raw CSV processing and Exploratory Data Analysis (EDA) to a high-performance interactive GUI.

---

## 🎨 Professional Suite (Features)
- **Interactive Executive Dashboard**: Visualizes consumer shopping behaviors, peak ordering times, and category-level demand distribution.
- **Content-Based Filtering**: Utilizes `TF-IDF Vectorization` and `Cosine Similarity` on item metadata (Aisles/Departments) to find structural matches.
- **Scientific Methodology**: Built-in technical documentation explaining the math behind the recommendations.
- **Premium UX**: Glassmorphism UI design with customized Plotly visualizations.

---

## 🔬 Algorithms & Techniques

### Content-Based Discovery
- **Logic**: Items are recommended based on their categorical profile.
- **Tech**: `TfidfVectorizer` from Scikit-Learn.
- **Metric**: `Cosine Similarity` (Angular distance between product vectors).

### Collaborative Filtering (Backend Ready)
- **Logic**: Matrix Factorization using `TruncatedSVD`.
- **Latency**: Sub-second recommendation retrieval via latent factor analysis.

---

## 🛠️ Tech Stack
- **Core**: Python 3.10
- **Data**: Pandas, Numpy
- **ML**: Scikit-Learn (SVD, TF-IDF)
- **Visualization**: Plotly, Streamlit
- **DevOps**: Project logic is modularized in `recommender.py` for easy scaling.

---

## 🚀 Installation & Launch

1. **Clone the repository**:
   ```bash
   git clone <your-repo-link>
   cd recomend
   ```

2. **Data Setup**:
   The dataset is too large to be hosted on GitHub.
   
   - Download the **Instacart Market Basket Analysis** dataset from [Kaggle](https://www.kaggle.com/c/instacart-market-basket-analysis/data).
   - Extract the CSV files (`orders.csv`, `products.csv`, etc.) into a folder named `data_user/` in the project root.

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Application**:
   ```bash
   streamlit run app.py
   ```

---

## 📊 Sample Insights from the Project
- **Peak Hour**: Shopping activity peaks between 10 AM and 4 PM.
- **Sunday/Monday Peak**: Sundays and Mondays are the busiest days for grocery fulfillment.
- **Treemap View**: Organic produce dominates the top-selling charts across almost all departments.

---

Developed with 💖 for a Data Science Portfolio.
