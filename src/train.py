import os
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from .model import build_model


base_path = r'C:\project_structure\project_structure'
processed_dir = base_path + r'\data\preprocessed'
models_dir = base_path + r'\models'
MODEL_PATH = models_dir + r'\zomato_model.pkl'

def load_processed_data():
    print(f"Loading data from {processed_dir}...")
    if not os.path.exists(processed_dir):
        raise FileNotFoundError(f"Error: Folder not found at {processed_dir}")

    X_train = pd.read_csv(processed_dir + r'\X_train.csv')
    X_val = pd.read_csv(processed_dir + r'\X_test.csv')
    y_train = pd.read_csv(processed_dir + r'\y_train.csv').values.ravel()
    y_val = pd.read_csv(processed_dir + r'\y_test.csv').values.ravel()

    return X_train, X_val, y_train, y_val

def train():
    print("=== TRAINING START ===")

    X_train, X_val, y_train, y_val = load_processed_data()
    print(f"Train size: {len(X_train)} rows")
    print(f"Test size: {len(X_val)} rows")
    print("-" * 60)

    # We will loop through these just to show you the reports
    models_to_test = ['logistic', 'decision_tree', 'random_forest']

    for m_type in models_to_test:
        print(f"\n>>> TESTING MODEL: {m_type.upper()}")
        
        # Build & Train
        model = build_model(model_type=m_type)
        model.fit(X_train, y_train)
        
        # Predict
        preds = model.predict(X_val)
        
        # PRINT THE FULL REPORT
        print(f"Accuracy: {accuracy_score(y_val, preds) * 100:.2f}%")
        print("Confusion Matrix:")
        print(confusion_matrix(y_val, preds))
        print("Classification Report:")
        print(classification_report(y_val, preds))
        print("-" * 60)

    # 3. SAVE THE FINAL MODEL
    # CHANGE THIS STRING to 'logistic' or 'decision_tree' if you prefer them.
    FINAL_CHOICE = 'random_forest'
    
    print(f"\nSaving Final Choice: {FINAL_CHOICE.upper()}")
    final_model = build_model(model_type=FINAL_CHOICE)
    final_model.fit(X_train, y_train)
    
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)

    joblib.dump(final_model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")

if __name__ == "__main__":
    train()