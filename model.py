# model.py
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

def load_and_prepare_data():
    """Load the Iris dataset and prepare it for binary classification"""
    # Load Iris dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    # Convert to DataFrame for better understanding
    df = pd.DataFrame(X, columns=iris.feature_names)
    df['species'] = y
    df['species_name'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
    
    # Create binary target: 1 for virginica, 0 for others
    y_binary = (y == 2).astype(int)
    
    return X, y_binary, iris.feature_names, df

def train_models(X, y):
    """Train multiple models and select the best one"""
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define models to try
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'SVM': SVC(random_state=42, probability=True)
    }
    
    best_model = None
    best_score = 0
    model_results = {}
    
    # Train and evaluate each model
    for name, model in models.items():
        # Train the model
        model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
        
        # Store results
        model_results[name] = {
            'model': model,
            'accuracy': accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
        
        print(f"\n{name}:")
        print(f"  Test Accuracy: {accuracy:.4f}")
        print(f"  Cross-validation Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        
        # Update best model
        if accuracy > best_score:
            best_score = accuracy
            best_model = model
    
    print(f"\nBest model: {type(best_model).__name__}")
    print(f"Best accuracy: {best_score:.4f}")
    
    return best_model, scaler, X_test_scaled, y_test, model_results

def evaluate_model(model, X_test, y_test, feature_names):
    """Evaluate the model and print detailed metrics"""
    y_pred = model.predict(X_test)
    
    print("\n" + "="*50)
    print("MODEL EVALUATION REPORT")
    print("="*50)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, 
                              target_names=['Not Virginica', 'Virginica']))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Feature importance (if available)
    if hasattr(model, 'coef_'):
        importance = np.abs(model.coef_[0])
        print("\nFeature Importance (coefficients):")
        for name, imp in zip(feature_names, importance):
            print(f"  {name}: {imp:.4f}")
    elif hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        print("\nFeature Importance:")
        for name, imp in zip(feature_names, importance):
            print(f"  {name}: {imp:.4f}")

def save_model(model, scaler, filename='iris_model.joblib'):
    """Save the model and scaler"""
    model_data = {
        'model': model,
        'scaler': scaler
    }
    joblib.dump(model_data, filename)
    print(f"\nModel saved to {filename}")

def main():
    print("Training Iris Virginica Classifier")
    print("="*50)
    
    # Load data
    X, y, feature_names, df = load_and_prepare_data()
    
    print(f"\nDataset shape: {X.shape}")
    print(f"Virginica samples: {y.sum()}")
    print(f"Other samples: {len(y) - y.sum()}")
    
    # Train models
    best_model, scaler, X_test, y_test, results = train_models(X, y)
    
    # Evaluate best model
    evaluate_model(best_model, X_test, y_test, feature_names)
    
    # Save the model
    save_model(best_model, scaler)

if __name__ == "__main__":
    main()