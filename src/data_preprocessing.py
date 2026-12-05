import pandas as pd
import re

print("==============================")
print("WOMEN SAFETY ANALYTICS PROJECT")
print("DATA PREPROCESSING")
print("==============================")

# STEP 1: Load Dataset
df = pd.read_csv(
    "dataset/women_safety_messages.csv"
)

print("\n1. Dataset Loaded Successfully")
print(df.head())

# STEP 2: Dataset Information
print("\n2. Dataset Shape:")
print(df.shape)

print("\n3. Dataset Information")
df.info()

# STEP 3: Check Missing Values
print("\n4. Missing Values")
print(df.isnull().sum())

#STEP 4: Remove Missing values
df = df.dropna(subset=["text", "label"])

# STEP 5: Remove Duplicates
df = df.drop_duplicates()

print("\n5. After Cleaning")
print(df.shape)

# STEP 6: Text Cleaning Function
def clean_text(text):
    text = str(text)

    text = text.lower()

    text = re.sub(
        r"[^a-zA-Z\s']",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# STEP 7: Apply NLP Cleaning
df["clean_text"] = df["text"].apply(clean_text)

print("\n6. Original and Cleaned Text")
print(df[["text", "clean_text"]].head(10))


# STEP 8: Check Categories
print("\n7. Message Categories")
print(df["label"].value_counts())

# STEP 9: Save Cleaned Dataset
df.to_csv(
    "dataset/cleaned_women_safety.csv",
    index=False
)

print("\n8. Cleaned Dataset Saved Successfully!")

print("\nDAY 2 COMPLETED!")

