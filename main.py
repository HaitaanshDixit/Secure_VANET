import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix


def plot_roc(model, X, y, title):
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X)[:, 1]
    else:
        y_prob = model.decision_function(X)

    fpr, tpr, _ = roc_curve(y, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5,4))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0,1], [0,1], linestyle='--')
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()

    return fig


def plot_feature_importance(model, feature_names):
    if hasattr(model, "feature_importances_"):

        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        fig, ax = plt.subplots(figsize=(6,4))
        ax.bar(range(len(importances)), importances[indices])
        ax.set_xticks(range(len(importances)))
        ax.set_xticklabels(feature_names[indices], rotation=45)
        ax.set_title("Feature Importance")
        plt.tight_layout()

        return fig

    return None


def plot_conf_matrix(model, X, y, title):
    y_pred = model.predict(X)
    cm = confusion_matrix(y, y_pred)

    fig, ax = plt.subplots(figsize=(4,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    plt.tight_layout()

    return fig

#  LOAD DATA 

df = pd.read_csv("src/vanet_malicious_nodes.csv")

xgb_model = joblib.load("saved_models/xgb_model.pkl")
lr_model = joblib.load("saved_models/lr_model.pkl")
scaler = joblib.load("saved_models/scaler.pkl")

feature_cols = df.drop(columns=['is_malicious', 'node_id']).columns

#  UI 

st.set_page_config(page_title="Secure VANET", layout="wide")

st.title("Secure VANET Using Machine Learning")
st.markdown("### ML-based detection of malicious nodes in VANET")

# Sidebar
st.sidebar.title("Navigation")
option = st.sidebar.radio("Go to", ["EDA", "Manual Prediction", "Random Demo"])

#  EDA 

if option == "EDA":

    st.header("📊 Exploratory Data Analysis")

    # Target Distribution
    st.subheader("Target Distribution")
    fig1, ax1 = plt.subplots(figsize=(4,3))
    sns.countplot(x='is_malicious', data=df, ax=ax1)
    plt.tight_layout()
    st.pyplot(fig1, use_container_width=True)

    # Correlation Heatmap
    st.subheader("Correlation Heatmap")
    corr_df = df.drop(columns=['node_id'])
    fig2, ax2 = plt.subplots(figsize=(10, 6))  # bigger width
    sns.heatmap(
    corr_df.corr(),
    cmap="coolwarm",
    ax=ax2,
    cbar=True
    )
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right', fontsize=8)
    ax2.set_yticklabels(ax2.get_yticklabels(), fontsize=8)
    plt.tight_layout()
    st.pyplot(fig2, use_container_width=True)

    # Attack Activity
    st.subheader("Attack Activity")
    attack_cols = [
        'false_packet_injection',
        'blackhole_attack_attempts',
        'sybil_attack_attempts',
        'denial_of_service'
    ]

    fig3, ax3 = plt.subplots(figsize=(5,3))
    df[attack_cols].sum().plot(kind='bar', ax=ax3)
    plt.xticks(rotation=25)
    plt.tight_layout()
    st.pyplot(fig3, use_container_width=True)

    # Node Positions
    st.subheader("Node Positions")
    fig4, ax4 = plt.subplots(figsize=(5,4))
    ax4.scatter(
        df['position_x'],
        df['position_y'],
        c=df['is_malicious'],
        cmap='coolwarm',
        alpha=0.5,          # transparency (IMPORTANT)
        s=10                # smaller dots
    )
    ax4.set_xlabel("X Position")
    ax4.set_ylabel("Y Position")
    ax4.set_title("Node Positions (Malicious vs Normal)")
    plt.tight_layout()
    st.pyplot(fig4, use_container_width=True)

    # Prepare data
    X = df.drop(columns=['is_malicious', 'node_id'])
    y = df['is_malicious']
    X_scaled = scaler.transform(X)

    # ROC Curves
    st.subheader("ROC Curve Comparison")
    st.markdown("Higher AUC → Better model performance")

    col1, col2 = st.columns(2)

    with col1:
        st.pyplot(plot_roc(xgb_model, X_scaled, y, "XGBoost ROC"),
                  use_container_width=True)

    with col2:
        st.pyplot(plot_roc(lr_model, X_scaled, y, "Logistic Regression ROC"),
                  use_container_width=True)

    # Confusion Matrix
    st.subheader("Confusion Matrix")

    col1, col2 = st.columns(2)

    with col1:
        st.pyplot(plot_conf_matrix(xgb_model, X_scaled, y, "XGBoost"),
                  use_container_width=True)

    with col2:
        st.pyplot(plot_conf_matrix(lr_model, X_scaled, y, "Logistic Regression"),
                  use_container_width=True)

    # Feature Importance
    st.subheader("Feature Importance (XGBoost)")
    st.markdown("Top features driving prediction are attack-related indicators.")

    fig_imp = plot_feature_importance(xgb_model, feature_cols)

    if fig_imp:
        st.pyplot(fig_imp, use_container_width=True)

#  MANUAL 

#  MANUAL 

elif option == "Manual Prediction":

    st.header("Manual Prediction")

    packet_drop_ratio = st.slider("Packet Drop Ratio", 0.0, 1.0, 0.1)
    latency = st.number_input("Latency", value=10.0)
    signal_strength = st.number_input("Signal Strength", value=-70.0)

    false_packet_injection = st.number_input("False Packet Injection", value=0)
    blackhole_attack_attempts = st.number_input("Blackhole Attack Attempts", value=0)
    sybil_attack_attempts = st.number_input("Sybil Attack Attempts", value=0)
    denial_of_service = st.number_input("DoS Attempts", value=0)

    position_x = st.number_input("Position X", value=0.0)
    position_y = st.number_input("Position Y", value=0.0)

    if st.button("Predict"):

        # Step 1: Create full feature dictionary with ALL columns
        input_dict = {}

        for col in feature_cols:
            input_dict[col] = df[col].mean()   # default = average

        # Step 2: Override with user inputs
        input_dict.update({
            'packet_drop_ratio': packet_drop_ratio,
            'latency': latency,
            'signal_strength': signal_strength,
            'false_packet_injection': false_packet_injection,
            'blackhole_attack_attempts': blackhole_attack_attempts,
            'sybil_attack_attempts': sybil_attack_attempts,
            'denial_of_service': denial_of_service,
            'position_x': position_x,
            'position_y': position_y
        })

        # Step 3: Create dataframe in correct order
        features = pd.DataFrame([input_dict])[feature_cols]

        # Step 4: Scale
        features_scaled = scaler.transform(features)

        # Predictions
        xgb_pred = xgb_model.predict(features_scaled)[0]
        xgb_prob = xgb_model.predict_proba(features_scaled)[0][1]

        lr_pred = lr_model.predict(features_scaled)[0]
        lr_prob = lr_model.predict_proba(features_scaled)[0][1]

        # Correct confidence
        xgb_conf = xgb_prob if xgb_pred == 1 else 1 - xgb_prob
        lr_conf = lr_prob if lr_pred == 1 else 1 - lr_prob

        st.subheader("🔍 Model Comparison")

        col1, col2 = st.columns(2)

        with col1:
            st.write("### XGBoost")
            st.write("Malicious" if xgb_pred == 1 else "Normal")
            st.write(f"Confidence: {xgb_conf:.2f}")

        with col2:
            st.write("### Logistic Regression")
            st.write("Malicious" if lr_pred == 1 else "Normal")
            st.write(f"Confidence: {lr_conf:.2f}")
#  RANDOM DEMO 

elif option == "Random Demo":

    st.header("Random Sample Demonstration")

    if st.button("Pick Random Node"):

        sample = df.sample(1, random_state=np.random.randint(0, 10000))

        st.subheader("Selected Data Point")
        st.write(sample)

        X_sample = sample[feature_cols]
        y_actual = sample['is_malicious'].values[0]

        X_scaled = scaler.transform(X_sample)

        # Predictions
        xgb_pred = xgb_model.predict(X_scaled)[0]
        xgb_prob = xgb_model.predict_proba(X_scaled)[0][1]

        lr_pred = lr_model.predict(X_scaled)[0]
        lr_prob = lr_model.predict_proba(X_scaled)[0][1]

        # Correct confidence
        xgb_conf = xgb_prob if xgb_pred == 1 else 1 - xgb_prob
        lr_conf = lr_prob if lr_pred == 1 else 1 - lr_prob

        st.subheader("Model Comparison")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.write("### Actual")
            st.write("Malicious" if y_actual == 1 else "Normal")

        with col2:
            st.write("### XGBoost")
            st.write("Malicious" if xgb_pred == 1 else "Normal")
            st.write(f"Confidence: {xgb_conf:.2f}")

        with col3:
            st.write("### Logistic Regression")
            st.write("Malicious" if lr_pred == 1 else "Normal")
            st.write(f"Confidence: {lr_conf:.2f}")

        # Validation
        st.subheader("Validation")

        if xgb_pred == y_actual:
            st.success("XGBoost matched actual")
        else:
            st.error("XGBoost mismatch")

        if lr_pred == y_actual:
            st.success("Logistic Regression matched actual")
        else:
            st.error("Logistic Regression mismatch")