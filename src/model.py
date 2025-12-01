from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

def build_model(model_type='random_forest'):
    if model_type == 'logistic':
        print("   -> Config: Logistic Regression")
        return LogisticRegression(random_state=42)
    
    elif model_type == 'decision_tree':
        print("   -> Config: Decision Tree")
        return DecisionTreeClassifier(random_state=42)
    
    elif model_type == 'random_forest':
        print("   -> Config: Random Forest (Winner)")
        return RandomForestClassifier(n_estimators=100, random_state=42)
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")