import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import joblib
import os

#--------------------------------------------------------------------------------------------------

def perform_eda(df):
    print("\nDataset Info:")
    print(df.info())

    print("\nClass Distribution:")
    print(df.iloc[:, -1].value_counts())

    # Target distribution
    plt.figure(figsize=(5, 4))
    sns.countplot(x='is_malicious', data=df)
    plt.title("Target Distribution")
    plt.tight_layout()
    plt.show()

    # Correlation heatmap
    plt.figure(figsize=(6, 5))
    sns.heatmap(df.corr(), annot=False, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()

    # Attack activity
    attack_cols = [
        'false_packet_injection',
        'blackhole_attack_attempts',
        'sybil_attack_attempts',
        'denial_of_service'
    ]

    plt.figure(figsize=(6, 4))
    df[attack_cols].sum().plot(kind='bar')
    plt.title("Total Attack Activity")
    plt.xticks(rotation=30)   #important for visibility
    plt.tight_layout()
    plt.show()

    # Scatter plot
    plt.figure(figsize=(5, 4))
    plt.scatter(df['position_x'], df['position_y'],
                c=df['is_malicious'], cmap='coolwarm')
    plt.title("Node Positions (Malicious vs Normal)")
    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.tight_layout()
    plt.show()



#--------------------------------------------------------------------------------------------------

def preprocess_data(df):
    df = df.drop(columns=['node_id'])

    # Assuming last column is target
    y = df['is_malicious']
    X = df.drop(columns=['is_malicious'])

    # Handle missing values
    X = X.fillna(X.mean())

    # Feature Scaling
    #scaler = StandardScaler()
    #X_scaled = scaler.fit_transform(X)

    return X, y

#--------------------------------------------------------------------------------------------------

def train_models(df, X_train, y_train):
    models = {}

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    models["Logistic Regression"] = lr

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100)
    rf.fit(X_train, y_train)
    models["Random Forest"] = rf

    # XGBoost
    xgb = XGBClassifier(eval_metric='logloss')
    xgb.fit(X_train, y_train)
    models["XGBoost"] = xgb

    return models

#--------------------------------------------------------------------------------------------------

def evaluate_models(models, X_train, y_train, X_test, y_test):
    results = []

    best_model = None
    best_score = 0

    for name, model in models.items():
        print(f"\n🔹 Evaluating: {name}")

        # Predictions
        y_pred_test = model.predict(X_test)
        y_pred_train = model.predict(X_train)

        # Metrics (Test)
        acc_test = accuracy_score(y_test, y_pred_test)
        prec = precision_score(y_test, y_pred_test, zero_division=0)
        rec = recall_score(y_test, y_pred_test, zero_division=0)
        f1 = f1_score(y_test, y_pred_test, zero_division=0)

        # Train Accuracy
        acc_train = accuracy_score(y_train, y_pred_train)

        results.append([name, acc_train, acc_test, prec, rec, f1])

        print(f"Train Accuracy: {acc_train:.4f}")
        print(f"Test Accuracy : {acc_test:.4f}")
        print(f"Precision     : {prec:.4f}")
        print(f"Recall        : {rec:.4f}")
        print(f"F1 Score      : {f1:.4f}")

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred_test)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot()
        plt.title(f"{name} - Confusion Matrix")
        plt.show()

        # Best model based on F1
        if f1 > best_score:
            best_score = f1
            best_model = model
            best_model_name = name

    # Comparison table
    results_df = pd.DataFrame(results, columns=[
        "Model", "Train Accuracy", "Test Accuracy", "Precision", "Recall", "F1 Score"
    ])

    print("\nModel Comparison Table:")
    print(results_df)
    return best_model, best_model_name

def plot_roc_curve(model, X_test, y_test, model_name):
    # Safety (optional but good)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.decision_function(X_test)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], linestyle='--')

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()   # important
    plt.show()

def plot_feature_importance(model, feature_names):
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        plt.figure(figsize=(6, 4))
        plt.title("Feature Importance")
        plt.bar(range(len(importances)), importances[indices])
        plt.xticks(range(len(importances)), feature_names[indices], rotation=45)
        plt.tight_layout()   # key fix
        plt.show()

#--------------------------------------------------------------------------------------------------

def main():
    np.random.seed(42)
    df = pd.read_csv("src/vanet_malicious_nodes.csv")
    print("Data Loaded Successfully\n")
    print(df.head())

    perform_eda(df)

    X, y = preprocess_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    models = train_models(df, X_train, y_train)

    xgb_model = models["XGBoost"]
    lr_model = models["Logistic Regression"]
    #os.makedirs("saved_models", exist_ok=True)
    #joblib.dump(xgb_model, "saved_models/xgb_model.pkl")
    #joblib.dump(lr_model, "saved_models/lr_model.pkl")
    #joblib.dump(scaler, "saved_models/scaler.pkl")
    #print("\nModels and scaler saved successfully!")

    best_model, best_model_name = evaluate_models(models, X_train, y_train, X_test, y_test)

    plot_roc_curve(xgb_model, X_test, y_test, "XGBoost")
    plot_roc_curve(lr_model, X_test, y_test, "Logistic Regression")

    plot_feature_importance(xgb_model, df.drop(columns=['is_malicious', 'node_id']).columns)

    #save_model(best_model, scaler)

if __name__ == "__main__":
    main()