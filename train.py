import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# 1) Load dataset

url  =  "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"

df = pd.read_csv(url)

print("Columns:", df.columns.tolist())

print(df.head())



# 2) Input features & Output

X = df[["Pregnancies", "Glucose", "BloodPressure", "BMI", "Age"]]

y = df["Outcome"]



# 3) Split

X_train, X_test, y_train, y_test = train_test_split(

    X, y, test_size=0.2, random_state=42

)



# 4) Train model

model = RandomForestClassifier()

model.fit(X_train, y_train)



# 5) Save model

joblib.dump(model, "diabetes_model.pkl")

print("Model saved as diabetes_model.pkl")

