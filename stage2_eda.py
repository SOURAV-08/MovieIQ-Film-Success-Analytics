import os
import ast
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure assets directory exists for saved charts
os.makedirs("assets", exist_ok=True)

# Load data
df = pd.read_csv("movies.csv")
df['success'] = (df['revenue'] > df['budget']).astype(int)

# 1. Budget vs Revenue Scatter Plot
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x='budget', y='revenue', hue='success', alpha=0.7, palette={1: 'green', 0: 'red'})
plt.title('Budget vs Revenue')
plt.xlabel('Budget ($)')
plt.ylabel('Revenue ($)')
plt.savefig('assets/budget_vs_revenue.png', bbox_inches='tight')
plt.close()

# 2. Genre Trends
def parse_genres(genre_str):
    try:
        items = ast.literal_eval(str(genre_str))
        return [item['name'] for item in items if 'name' in item]
    except Exception:
        return []

df['genre_list'] = df['genres'].apply(parse_genres)
genre_df = df.explode('genre_list')
genre_counts = genre_df['genre_list'].value_counts()
genre_success_rate = genre_df.groupby('genre_list')['success'].mean()

fig, ax1 = plt.subplots(figsize=(10, 5))
genre_counts.plot(kind='bar', color='skyblue', ax=ax1, width=0.4, position=1, label='Movie Count')
ax2 = ax1.twinx()
genre_success_rate.plot(kind='bar', color='orange', ax=ax2, width=0.4, position=0, label='Success Rate')
ax1.set_ylabel('Number of Movies')
ax2.set_ylabel('Success Rate')
plt.title('Genre Breakdown: Frequency vs Success Rate')
plt.savefig('assets/genre_trends.png', bbox_inches='tight')
plt.close()

# 3. Correlation Heatmap
plt.figure(figsize=(8, 6))
numeric_cols = ['budget', 'revenue', 'popularity', 'runtime', 'vote_average', 'success']
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.savefig('assets/correlation_heatmap.png', bbox_inches='tight')
plt.close()

print("Stage 2 EDA complete. All charts saved to assets/")