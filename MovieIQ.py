import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ast
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

st.set_page_config(page_title="MovieIQ Dashboard", layout="wide")

@st.cache_data
def load_and_preprocess_data():
    df = pd.read_csv("movies.csv")
    df['success'] = (df['revenue'] > df['budget']).astype(int)
    
    def parse_genres(genre_str):
        try:
            items = ast.literal_eval(str(genre_str))
            return [item['name'] for item in items if 'name' in item]
        except Exception:
            return []
            
    df['genre_list'] = df['genres'].apply(parse_genres)
    df['primary_genre'] = df['genre_list'].apply(lambda x: x[0] if len(x) > 0 else 'Unknown')
    return df

df = load_and_preprocess_data()

st.title("🎬 MovieIQ — Predictive Analytics on Film Success")
st.markdown("An interactive application to analyze movie performance indicators and predict financial success.")

# Sidebar Filters
st.sidebar.header("Filter Movies")
all_genres = sorted(list(set([g for sublist in df['genre_list'] for g in sublist])))
selected_genre = st.sidebar.selectbox("Select Genre", ["All"] + all_genres)
min_vote = st.sidebar.slider("Minimum Vote Average", min_value=0.0, max_value=10.0, value=0.0, step=0.1)

# Filter dataset
filtered_df = df[df['vote_average'] >= min_vote]
if selected_genre != "All":
    filtered_df = filtered_df[filtered_df['genre_list'].apply(lambda x: selected_genre in x)]

st.write(f"Displaying **{len(filtered_df)}** movies matching criteria.")

# Main Tabs
tab1, tab2, tab3 = st.tabs(["📊 Exploratory Analysis & Stats", "🤖 Predictive Model", "🎯 Interactive Prediction"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Budget vs. Revenue")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=filtered_df, x='budget', y='revenue', hue='success', palette={1: 'green', 0: 'red'}, ax=ax)
        st.pyplot(fig)
        
    with col2:
        st.subheader("Correlation Heatmap")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(filtered_df[['budget', 'revenue', 'popularity', 'runtime', 'vote_average']].corr(), annot=True, cmap='coolwarm', ax=ax)
        st.pyplot(fig)

    st.subheader("Statistical Testing")
    t_stat, t_pval = stats.ttest_ind(df[df['success'] == 1]['vote_average'], df[df['success'] == 0]['vote_average'])
    st.write(f"**T-Test (Vote Average vs Success):** t-statistic = {t_stat:.4f}, p-value = {t_pval:.4f}")

with tab2:
    st.subheader("Random Forest Model Performance")
    X = df[['budget', 'popularity', 'runtime', 'vote_average']]
    y = df['success']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2%}")
    c2.metric("Precision", f"{precision_score(y_test, y_pred):.2%}")
    c3.metric("Recall", f"{recall_score(y_test, y_pred):.2%}")

with tab3:
    st.subheader("Predict Film Success")
    b = st.number_input("Budget ($)", min_value=100000, value=50000000)
    p = st.number_input("Popularity Score", min_value=0.0, value=50.0)
    r = st.number_input("Runtime (minutes)", min_value=30, value=120)
    v = st.number_input("Expected Vote Average", min_value=0.0, max_value=10.0, value=6.5)
    
    if st.button("Predict Success"):
        pred = rf.predict([[b, p, r, v]])[0]
        if pred == 1:
            st.success("🎉 Prediction: Successful Film!")
        else:
            st.error("⚠️ Prediction: Unsuccessful Film")