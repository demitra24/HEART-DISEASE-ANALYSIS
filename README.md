❤️ Heart Disease Analysis & Prediction
📌 Project Overview

This project focuses on analyzing patient health data to identify key factors influencing heart disease and building a machine learning model to predict the risk of heart disease.

It combines data analysis, machine learning, and data visualization to provide meaningful insights and a prediction system.

🎯 Objectives
Analyze medical data to identify patterns related to heart disease
Build machine learning models for prediction
Compare model performance
Create an interactive dashboard for visual insights
Enable user-based prediction system
📂 Dataset Information

The dataset contains the following features:

Age
Sex
ChestPainType
RestingBP
Cholesterol
FastingBS
RestingECG
MaxHR
ExerciseAngina
Oldpeak
ST_Slope
HeartDisease (Target Variable)
🛠️ Technologies Used
Python
Pandas, NumPy
Scikit-learn
Power BI
Excel
⚙️ Project Workflow
1. Data Cleaning
Handled inconsistent values
Encoded categorical data
Prepared dataset for analysis
2. Data Analysis
Explored relationships between features
Identified patterns affecting heart disease
3. Machine Learning
Models used:
Naive Bayes
Random Forest
Evaluation metrics:
Accuracy
Precision
Recall
F1 Score
4. Prediction System
Takes user input (age, BP, cholesterol, etc.)
Predicts heart disease risk
Displays probability and risk level
5. Dashboard
Built in Power BI
Visualizes:
Age vs Disease
Chest Pain vs Disease
Cholesterol patterns
Heart rate trends
📊 Key Insights
Heart disease risk increases with age
Asymptomatic chest pain shows higher risk
High cholesterol contributes to higher disease probability
Exercise-induced angina increases risk
Lower maximum heart rate is associated with higher disease cases
🚀 How to Run the Project
🔹 Step 1: Download the Project
Clone the repository:
Step 2: Install Required Libraries

Open terminal / command prompt and run:

pip install pandas numpy scikit-learn
🔹 Step 3: Set File Path

Make sure your dataset path is correct in code:

df = pd.read_csv(r'C:\Users\hp\OneDrive\Desktop\heart\hearts.csv')

OR place hearts.csv in same folder as .py file and use:

df = pd.read_csv('hearts.csv')
🔹 Step 4: Run the Python File
python hd.py

👉 The model will train and ask for user input
👉 Enter patient details to get prediction

🧠 Sample Input
Age: 45
Sex: M
ChestPainType: ATA
RestingBP: 120
Cholesterol: 200
FastingBS: 0
RestingECG: Normal
MaxHR: 150
ExerciseAngina: N
Oldpeak: 1.0
ST_Slope: Up
📈 Dashboard Usage
Open Power BI
Load hearts.csv
Create visuals:
Age vs Disease
Chest Pain vs Disease
Cholesterol Scatter Plot
Use slicers for filtering
📁 Project Structure
Heart-Disease-Project/
│
├── hearts.csv
├── hd.py
├── dashboard.pbix
├── README.md
📌 Conclusion

This project demonstrates how data analysis, machine learning, and visualization can be combined to predict heart disease and extract meaningful healthcare insights.
