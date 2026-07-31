import ast
import pandas as pd
from scipy import stats

# Load data
df = pd.read_csv("movies.csv")
df['success'] = (df['revenue'] > df['budget']).astype(int)

# Helper function to extract primary genre
def parse_genres(genre_str):
    try:
        items = ast.literal_eval(str(genre_str))
        return [item['name'] for item in items if 'name' in item]
    except Exception:
        return []

df['genre_list'] = df['genres'].apply(parse_genres)
df['primary_genre'] = df['genre_list'].apply(lambda x: x[0] if len(x) > 0 else 'Unknown')

print("--- STAGE 3 STATISTICAL TESTING RESULTS ---")

# 1. Two-Sample T-Test (Numeric feature: vote_average vs success)
success_votes = df[df['success'] == 1]['vote_average']
fail_votes = df[df['success'] == 0]['vote_average']

t_stat, t_p_val = stats.ttest_ind(success_votes, fail_votes)

print("\n1. T-Test Results (vote_average):")
print(f"   t-statistic: {t_stat:.4f}")
print(f"   p-value:     {t_p_val:.4f}")

# 2. Chi-Square Test of Independence (Categorical feature: primary_genre vs success)
contingency_tab = pd.crosstab(df['primary_genre'], df['success'])
chi2, chi2_p_val, dof, expected = stats.chi2_contingency(contingency_tab)

print("\n2. Chi-Square Test Results (primary_genre vs success):")
print(f"   chi2:        {chi2:.4f}")
print(f"   p-value:     {chi2_p_val:.4f}")
print(f"   degrees of freedom: {dof}")