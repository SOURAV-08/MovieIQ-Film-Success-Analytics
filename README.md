# 🎬 MovieIQ — Predictive Analytics on Film Success

MovieIQ is an end-to-end data science and machine learning project that analyzes film performance indicators and predicts whether a movie will be financially successful ($\text{revenue} > \text{budget}$). The project includes complete exploratory data analysis, formal hypothesis testing, a Random Forest classification model, and an interactive Streamlit web dashboard.

---

## 📌 Project Overview

* **Objective:** Build a predictive classification pipeline and dashboard to assess film profitability risk.
* **Target Variable:** `success` ($1$ if $\text{revenue} > \text{budget}$, else $0$).
* **Tech Stack:** Python, Pandas, NumPy, SciPy, Scikit-Learn, Matplotlib, Seaborn, Streamlit.

---

## 📊 Key Findings

1. **Exploratory Data Analysis (EDA):**
   * Strong positive correlation ($r = 0.76$) between production budget and box office revenue.
   * Action, Adventure, and Animation are the most frequent genres in the dataset.
   * The overall dataset has an $80.7\%$ baseline success rate.

2. **Statistical Hypothesis Testing:**
   * **T-Test (Ratings vs Success):** $t = -1.0343, p = 0.3011$ $\rightarrow$ User ratings show no statistically significant difference between successful and failed films.
   * **Chi-Square Test (Genre vs Success):** $\chi^2 = 1.7731, p = 0.9946$ $\rightarrow$ Genre is not statistically associated with commercial success.

3. **Predictive Modeling (Random Forest):**
   * **Accuracy:** $80.25\%$
   * **Precision:** $80.65\%$
   * **Recall:** $99.38\%$
   * **Top Features:** Budget ($26.31\%$) and Popularity ($26.31\%$) were identified as the strongest predictors.

---

## 📁 Repository Structure

```text
├── assets/
│   ├── budget_vs_revenue.png
│   ├── genre_trends.png
│   └── correlation_heatmap.png
├── movies.csv
├── MovieIQ.py
├── requirements.txt
├── stage1_clean.py
├── stage2_eda.py
├── stage3_stats.py
└── stage4_model.py
