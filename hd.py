import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# =========================
# 1. Data Collection
# =========================
df = pd.read_csv('hearts.csv')
print("First 5 rows:\n", df.head())

# =========================
# 2. Data Preprocessing
# =========================
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

categorical_cols = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

print("\nProcessed Data:\n", df.head())

# =========================
# 3. Splitting Data
# =========================
X = df.drop(columns=['HeartDisease'])   # Input features
y = df['HeartDisease']                  # Target

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=12
)

print("\nShapes:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# =========================
# 4. Model Training
# =========================
from sklearn.naive_bayes import GaussianNB

model = GaussianNB()
model.fit(X_train, y_train)

# =========================
# 5. Model Evaluation
# =========================
y_pred = model.predict(X_test)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

print("\nEvaluation Metrics:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =========================
# 6. Model Prediction
# =========================
# Example input: [Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope]

sample_input = [[29, 0, 2, 100, 106, 1, 2, 80, 1, 1.0, 1]]

prediction = model.predict(sample_input)

if prediction[0] == 1:
    print("\nResult: Patient has Heart Disease. Consult a doctor.")
else:
    print("\nResult: Patient is Normal.")
