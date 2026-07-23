import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold,
    cross_val_score
)

from sklearn.preprocessing import StandardScaler

from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.svm import SVC

from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================
# Load Dataset
# ==========================

df = pd.read_csv("heart.csv")

print(df.head())

print(df.info())

print(df.isnull().sum())

# ==========================
# Features and Target
# ==========================

X = df.drop("target", axis=1)

y = df["target"]

# ==========================
# Train Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================
# Models
# ==========================

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Random Forest":
        RandomForestClassifier(random_state=42),

    "KNN":
        KNeighborsClassifier(),

    "SVM":
        SVC()

}

best_model = None
best_accuracy = 0

print("="*60)

for name, model in models.items():

    pipeline = Pipeline([

        ("scaler", StandardScaler()),

        ("model", model)

    ])

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    print(name)
    print("Cross Validation Accuracy:", scores.mean())

    pipeline.fit(X_train, y_train)

    prediction = pipeline.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        prediction
    )

    print("Test Accuracy:", accuracy)

    print(classification_report(
        y_test,
        prediction
    ))

    print("-"*60)

    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_model = pipeline

print("="*60)
print("Best Model Accuracy:", best_accuracy)
print("="*60)

# ==========================
# Hyperparameter Tuning
# ==========================

parameter = {

    "model__n_estimators":[100,200,300],

    "model__max_depth":[3,5,10,None],

    "model__min_samples_split":[2,5,10]

}

pipeline = Pipeline([

    ("scaler", StandardScaler()),

    ("model", RandomForestClassifier(random_state=42))

])

grid = GridSearchCV(

    pipeline,

    parameter,

    cv=5,

    scoring="accuracy",

    n_jobs=-1

)

grid.fit(X_train, y_train)

print("\nBest Parameters")

print(grid.best_params_)

print("Best CV Score")

print(grid.best_score_)

best_rf = grid.best_estimator_

prediction = best_rf.predict(X_test)

print("\nFinal Accuracy")

print(accuracy_score(
    y_test,
    prediction
))

print("\nConfusion Matrix")

print(confusion_matrix(
    y_test,
    prediction
))

print("\nClassification Report")

print(classification_report(
    y_test,
    prediction
))

print("\nEnter Patient Details")

age = float(input("Age: "))
sex = int(input("Sex (1=Male,0=Female): "))
cp = int(input("Chest Pain Type: "))
trestbps = float(input("Resting BP: "))
chol = float(input("Cholesterol: "))
fbs = int(input("Fasting Blood Sugar: "))
restecg = int(input("Rest ECG: "))
thalach = float(input("Max Heart Rate: "))
exang = int(input("Exercise Angina: "))
oldpeak = float(input("Old Peak: "))
slope = int(input("Slope: "))
ca = int(input("Major Vessels: "))
thal = int(input("Thal: "))

sample = [[
    age,
    sex,
    cp,
    trestbps,
    chol,
    fbs,
    restecg,
    thalach,
    exang,
    oldpeak,
    slope,
    ca,
    thal
]]

prediction = best_rf.predict(sample)

if prediction[0] == 1:
    print("\n⚠️ Heart Disease Detected")
else:
    print("\n✅ No Heart Disease Detected")