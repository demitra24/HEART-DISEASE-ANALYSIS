import pandas as pd
import warnings
warnings.filterwarnings('ignore')


df = pd.read_csv(r'C:\Users\hp\OneDrive\Desktop\heart\hearts.csv')


sex_map = {'M': 1, 'F': 0}
chest_map = {'ATA': 0, 'NAP': 1, 'ASY': 2, 'TA': 3}
ecg_map = {'NORMAL': 0, 'ST': 1, 'LVH': 2}
angina_map = {'N': 0, 'Y': 1}
slope_map = {'UP': 0, 'FLAT': 1, 'DOWN': 2}

df['Sex'] = df['Sex'].str.upper().map(sex_map)
df['ChestPainType'] = df['ChestPainType'].str.upper().map(chest_map)
df['RestingECG'] = df['RestingECG'].str.upper().map(ecg_map)
df['ExerciseAngina'] = df['ExerciseAngina'].str.upper().map(angina_map)
df['ST_Slope'] = df['ST_Slope'].str.upper().map(slope_map)


X = df.drop(columns=['HeartDisease'])
y = df['HeartDisease']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=12
)


from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

nb_model = GaussianNB()
rf_model = RandomForestClassifier()

nb_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)

print("\n✅ Models Trained!")


from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def evaluate(model, name):
    y_pred = model.predict(X_test)
    print(f"\n{name} Results:")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1 Score:", f1_score(y_test, y_pred))
    
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:\n", cm)
    
    # Explanation
    print("Explanation:")
    print("TN (Top-left): Correctly predicted NO disease")
    print("FP (Top-right): Wrongly predicted disease")
    print("FN (Bottom-left): Missed disease (dangerous)")
    print("TP (Bottom-right): Correctly predicted disease")

# Evaluate both
evaluate(nb_model, "Naive Bayes")
evaluate(rf_model, "Random Forest")


print("\nEnter Patient Details:")

age = int(input("Age: "))
sex = input("Sex (M/F): ").strip().upper()
chest = input("ChestPainType (ATA/NAP/ASY/TA): ").strip().upper()
bp = int(input("RestingBP: "))
chol = int(input("Cholesterol: "))
fbs = int(input("FastingBS (0/1): "))
ecg = input("RestingECG (Normal/ST/LVH): ").strip().upper()
hr = int(input("MaxHR: "))
angina = input("ExerciseAngina (Y/N): ").strip().upper()
oldpeak = float(input("Oldpeak: "))
slope = input("ST_Slope (Up/Flat/Down): ").strip().upper()


try:
    sex = sex_map[sex]
    chest = chest_map[chest]
    ecg = ecg_map[ecg]
    angina = angina_map[angina]
    slope = slope_map[slope]
except:
    print("\n❌ Invalid input!")
    exit()

input_data = [[age, sex, chest, bp, chol, fbs, ecg, hr, angina, oldpeak, slope]]


model = rf_model 

prediction = model.predict(input_data)
prob = model.predict_proba(input_data)

print("\n--- FINAL RESULT (Random Forest) ---")
print("Prediction:", prediction[0])

if prediction[0] == 1:
    print("⚠️ High Risk: Heart Disease")
else:
    print("✅ Low Risk: Normal")

print("Probability of Disease:", round(prob[0][1]*100, 2), "%")
