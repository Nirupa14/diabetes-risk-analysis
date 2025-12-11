import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.stats import mannwhitneyu
import warnings

# Suppress FutureWarnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# Load dataset
df = pd.read_csv(r"C:\Users\niru1\Downloads\pa8 dataset\diabetes_dataset_with_notes.csv")

# Standardizing column names (lowercase + strip spaces)
df.columns = df.columns.str.strip().str.lower()

# Check actual column names
print("Columns:", df.columns.tolist())

# Handling missing values dynamically
fill_values = {
    col: df[col].median() if df[col].dtype in ["int64", "float64"] else df[col].mode()[0] if not df[col].mode().empty else "Unknown"
    for col in ["bmi", "hba1c_level", "blood_glucose_level", "smoking_history"] if col in df.columns
}
df.fillna(fill_values, inplace=True)

# Removing Duplicates
df.drop_duplicates(inplace=True)

# Encoding Categorical Variables
for col in ["gender", "smoking_history"]:
    if col in df.columns:
        df[col] = pd.factorize(df[col])[0]  # Safer & Faster Encoding

# Define numeric columns
numeric_cols = ["age", "bmi", "hba1c_level", "blood_glucose_level"]

if all(col in df.columns for col in numeric_cols):
    # Standardizing Data
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[numeric_cols])

    # Applying PCA
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(scaled_data)

    # Plot PCA Results
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=pca_result[:, 0], y=pca_result[:, 1], hue=df["diabetes"], palette="coolwarm")
    plt.title("PCA Projection of Health Metrics")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(title="Diabetes")
    plt.show()

    # K-Means Clustering
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(scaled_data)

    # Plot clusters
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=df["hba1c_level"], y=df["blood_glucose_level"], hue=df["cluster"], palette="coolwarm")
    plt.title("K-Means Clustering of Patients")
    plt.xlabel("HbA1c Level")
    plt.ylabel("Blood Glucose Level")
    plt.legend(title="Cluster")
    plt.show()

# Display cleaned data info
print(df.info())
print(df.head())

def mann_whitney_test(feature):
    group1 = df[df["diabetes"] == 1][feature]
    group0 = df[df["diabetes"] == 0][feature]

    stat, p_value = mannwhitneyu(group1, group0, alternative='two-sided')

    print(f"\n📊 Mann-Whitney U Test for '{feature}':")
    print(f"   Statistic: {stat:.4f}")
    print(f"   P-value: {p_value:.4f}")
    if p_value < 0.05:
        print(f"   ✅ Significant difference in '{feature}' between diabetic and non-diabetic groups.")
    else:
        print(f"   ❌ No significant difference in '{feature}' between the two groups.")

# Run tests on selected features
for feature in ["hba1c_level", "bmi", "blood_glucose_level"]:
    if feature in df.columns:
        mann_whitney_test(feature)

# 4️⃣ Visualizations

# 1️⃣ Diabetes Class Distribution (Bar Plot)
plt.figure(figsize=(6, 4))
sns.countplot(x="diabetes", hue="diabetes", data=df, palette="Set2", legend=False)
plt.title("Diabetes Class Distribution")
plt.xlabel("Diabetes (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.show()

# 2️⃣ Age Distribution (Histogram)
plt.figure(figsize=(8, 5))
sns.histplot(df["age"], bins=30, kde=True, color="blue")
plt.title("Age Distribution of Patients")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

# 3️⃣ BMI by Diabetes Status (Box Plot)
if "bmi" in df.columns:
    plt.figure(figsize=(6, 4))
    sns.boxplot(x="diabetes", y="bmi", hue="diabetes", data=df, palette="coolwarm", dodge=False)
    plt.title("BMI Distribution by Diabetes Status")
    plt.xlabel("Diabetes (0 = No, 1 = Yes)")
    plt.ylabel("BMI")
    plt.show()

# 4️⃣ HbA1c vs Blood Glucose Level (Scatter Plot)
if "hba1c_level" in df.columns and "blood_glucose_level" in df.columns:
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x="hba1c_level", y="blood_glucose_level", hue="diabetes", data=df, palette="coolwarm", alpha=0.7)
    plt.title("HbA1c vs Blood Glucose Level")
    plt.xlabel("HbA1c Level")
    plt.ylabel("Blood Glucose Level")
    plt.legend(title="Diabetes")
    plt.show()

# 5️⃣ Feature Correlation Heatmap (Key Health Metrics)
correlation_cols = [col for col in ["age", "bmi", "hba1c_level", "blood_glucose_level", "diabetes"] if col in df.columns]
if len(correlation_cols) > 1:
    plt.figure(figsize=(10, 6))
    sns.heatmap(df[correlation_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap (Key Health Metrics)")
    plt.show()
