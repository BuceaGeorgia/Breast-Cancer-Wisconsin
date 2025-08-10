# 1. Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

# 2. Load data
df = pd.read_csv('data.csv')
df.drop(['id', 'Unnamed: 32'], axis=1, inplace=True)  # per common cleanup :contentReference[oaicite:1]{index=1}

# 3. Basic overview
print(df.shape)
display(df.head())
print(df.info())
print(df.describe())

# 4. Missing values check
print("Missing values per column:\n", df.isnull().sum())
# Typically this dataset has no missing values :contentReference[oaicite:2]{index=2}

# 5. Target distribution
print("Diagnosis counts:\n", df['diagnosis'].value_counts(normalize=True))
# Expect ~63% benign (B), ~37% malignant (M) :contentReference[oaicite:3]{index=3}

# 6. Encode target
df['diagnosis'] = df['diagnosis'].map({'B': 0, 'M': 1})

# 7. Correlation heatmap
# corr = df.drop('diagnosis', axis=1).corr()
corr = df.corr()

plt.figure(figsize=(14,12))
sns.heatmap(corr, cmap='coolwarm', annot=False)
plt.title('Feature Correlation Matrix')
plt.show()

# 8. Identify and handle multicollinearity (optional)
from sklearn.feature_selection import VarianceThreshold
# Or use techniques like removing features with correlation > 0.9 per R implementation :contentReference[oaicite:4]{index=4}

# 9. Distribution plots
# Create swarm plots for correlated features
correlated_features = ['concave_points_worst', 'perimeter_worst', 'radius_mean', 'area_mean']

fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Distribution of Correlated Features by Diagnosis', fontsize=16)

for i, feature in enumerate(correlated_features):
    row = i // 2
    col = i % 2
    sns.swarmplot(data=df, x='diagnosis', y=feature, ax=axes[row, col], palette='Set1')
    axes[row, col].set_title(f'{feature} by Diagnosis')
    axes[row, col].set_xlabel('Diagnosis (0=Benign, 1=Malignant)')
    axes[row, col].set_ylabel(feature)

plt.tight_layout()
plt.show()

# 10. PCA to explore separation
pca = PCA(n_components=2)
X_pca = pca.fit_transform(df.drop('diagnosis', axis=1))
plt.figure(figsize=(8,6))
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=df['diagnosis'], palette='Set1')
plt.title('PCA projection (2 components)')
plt.show()