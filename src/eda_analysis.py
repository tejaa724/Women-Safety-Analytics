
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("====================================")
print(" WOMEN SAFETY ANALYTICS PROJECT")
print(" EXPLORATORY DATA ANALYSIS")
print("====================================")

# STEP 1: Load Dataset
df = pd.read_csv(
    "dataset/cleaned_women_safety.csv"
)

print("\n1. Dataset Loaded")
print(df.head())

# STEP 2: Dataset Information
print("\n2. Dataset Shape")
print(df.shape)

print("\n3. Dataset Information")
df.info()

# STEP 3: Category Analysis
print("\n4. Category Counts")

category_counts = df["label"].value_counts()

print(category_counts)

# Create output folder
os.makedirs("eda_results", exist_ok=True)

# STEP 4: Bar Chart
plt.figure(figsize=(8, 5))

category_counts.plot(kind="bar")

plt.title("Women Safety Message Categories")
plt.xlabel("Category")
plt.ylabel("Number of Messages")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("eda_results/bar_chart.png")
plt.show()

# STEP 5: Pie Chart
plt.figure(figsize=(7, 7))

category_counts.plot(
    kind="pie",
    autopct="%1.1f%%"
)

plt.title("Category Distribution")
plt.ylabel("")
plt.tight_layout()

plt.savefig("eda_results/pie_chart.png")
plt.show()

# STEP 6: Message Length
df["message_length"] = (
    df["clean_text"].astype(str).apply(len)
)

print("\n5. Message Length")
print(df[["clean_text", "message_length"]].head())

# STEP 7: Histogram
plt.figure(figsize=(8, 5))

plt.hist(
    df["message_length"],
    bins=20
)

plt.title("Message Length Distribution")
plt.xlabel("Message Length")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig("eda_results/histogram.png")
plt.show()

# STEP 8: Seaborn Count Plot
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="label"
)

plt.title("Category Count Analysis")
plt.xlabel("Message Category")
plt.ylabel("Count")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig("eda_results/count_plot.png")
plt.show()

# STEP 9: Category-wise Message Length
print("\n6. Average Message Length")

print(
    df.groupby("label")["message_length"].mean()
)

# STEP 10: Save EDA Data
df.to_csv(
    "eda_results/eda_dataset.csv",
    index=False
)

print("\nEDA Analysis Completed Successfully!")

