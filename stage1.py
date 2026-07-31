import pandas as pd
import json
import ast

# 1. Load dataset
df = pd.read_csv("movies.csv")

# 2. Check shape and statistics
print("Shape:", df.shape)
print("\nSummary Statistics:")
print(df.describe())

# 3. Create target column
df['success'] = (df['revenue'] > df['budget']).astype(int)
print(f"\nProportion of successful movies: {df['success'].mean():.2%}")

# 4. Process genres string to list of genre names
def parse_genres(genre_str):
    try:
        items = ast.literal_eval(genre_str)
        return [item['name'] for item in items if 'name' in item]
    except Exception: 
        return []

df['genre_list'] = df['genres'].apply(parse_genres)
df['primary_genre'] = df['genre_list'].apply(lambda x: x[0] if len(x) > 0 else 'Unknown')

# Save preprocessed dataset
df.to_csv("movies_cleaned.csv", index=False)
print("Data cleaned and saved to movies_cleaned.csv")