
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_women_safety.csv")

# Remove missing values
df = df.dropna(subset=["clean_text", "label"])

# Convert text into numerical features
vectorizer = TfidfVectorizer(
    max_features=1000,
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(df["clean_text"])

# Labels
y = df["label"]

print("Original dataset shape:", df.shape)
print("TF-IDF matrix shape:", X.shape)

# Display feature names
print("\nFirst 20 Features:")
print(vectorizer.get_feature_names_out()[:20])

# Display numerical values
print("\nFirst message numerical representation:")
print(X[0].toarray())
