import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os
import sys
import sys
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def clean_rating(value):
    """Cleans '4.1/5' -> 4.1"""
    if (value == 'NEW' or value == '-'):
        return None 
    else:
        value = str(value).split('/')[0]
        return float(value)

def adjust_cost(value):
    """Cleans '1,200' -> 1200.0"""
    value = str(value) 
    if ',' in value:
        value = value.replace(',', '')
    return float(value)

def preprocess_zomato_data(df):
    """
    Main Pipeline Function.
    """
    # 1. Initial Cleanup
    df = df.drop_duplicates()
    
    # Drop useless columns
    cols_to_drop = ['url', 'address', 'phone', 'menu_item', 'dish_liked', 'reviews_list']
    df = df.drop(columns=cols_to_drop, errors='ignore')

    # Rename for consistency
    df.rename(columns={
        'approx_cost(for two people)': 'cost for two',
        'listed_in(type)': 'type',
        'listed_in(city)': 'city',
        'rate': 'rating'
    }, inplace=True)

    # Clean 'rating' column
    df['rating'] = df['rating'].apply(clean_rating)

    
    # Filter: Drop rows with less than 10 votes
    df = df[df['votes'] >= 10]

    # Impute Rating: Fill missing with Median
    median_rating = df['rating'].median()
    df['rating'] = df['rating'].fillna(median_rating)

    # Create Target
    df['Recommended'] = (df['rating'] >= 3.75).astype(int)

    # Clean 'cost' column
    df['cost'] = df['cost for two'].apply(adjust_cost)
    df.drop(columns=['cost for two'], inplace=True)
    
    # Impute Cost: Fill missing with Median
    df['cost'] = df['cost'].fillna(df['cost'].median())

    # Clean Categorical Rows
    # Drop rows where essential text data is missing
    df.dropna(subset=['rest_type', 'cuisines'], inplace=True)

    
    # Convert "casual dining" -> "Casual Dining"
    text_cols = ['online_order', 'book_table', 'location', 'rest_type', 'cuisines', 'type']
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip().str.title()

    save_path = r'C:\project_structure\project_structure\data\preprocessed\zomato_cleaned_text.csv'
    df.to_csv(save_path, index=False)
    print(f" Saved human-readable data to: {save_path}")
    # Drop the "Cheat Sheet" (rating) and "Junk" (name, city)
    X = df.drop(columns=['Recommended', 'rating', 'name', 'city'], errors='ignore')
    y = df['Recommended']

    # 8. Encode (Text -> Numbers) & Save Dictionary
    encoders_dict = {}
    
    for col in text_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        
        encoders_dict[col] = dict(zip(le.classes_, le.transform(le.classes_)))

    return X, y, encoders_dict


# ==========================================

if __name__ == "__main__":
   
    base_path = r'C:\project_structure\project_structure'
    data_path = base_path + r'\data\raw\zomato.csv'
    
    processed_dir = base_path + r'\data\preprocessed'
    models_dir = base_path + r'\models'
    MODEL_PATH = models_dir + r'\zomato_model.pkl'
    output_dir = processed_dir
    df_raw = pd.read_csv(data_path)
    
    X, y, encoders = preprocess_zomato_data(df_raw)

    def convert(o): return int(o)
    with open(base_path + r'\zomato_options.json', 'w') as f:
        json.dump(encoders, f, default=convert)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, models_dir + r'\zomato_scaler.pkl')

    # Save CSV files
    pd.DataFrame(X_train_scaled).to_csv(output_dir + r'\X_train.csv', index=False)
    pd.DataFrame(X_test_scaled).to_csv(output_dir + r'\X_test.csv', index=False)
    y_train.to_csv(output_dir + r'\y_train.csv', index=False)
    y_test.to_csv(output_dir + r'\y_test.csv', index=False)

    print("Done.")