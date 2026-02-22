"""
Docstring for models.train_models

src/models/train_models.py

Module for training machine learning models
Train multiple models and compare performance
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
import joblib
import os

def prepare_data(df):
    """
    Prepare data for machine learning 
    
    Parameters
    ----------
    df : pandas.DataFrame
        Cleaned diabetes data

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test, scaler)
    """

    # Separate features (X) and target (y)
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    # Split into train and test sets(80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=42,
        stratify=y)

    # Scale features (StandardScaler)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # return
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_all_models(X_train, y_train):
    """
    Docstring for train_all_models
    
    :param X_train: array
            Training features
    :param y_train: array
            Training labels

    Return
    ------
    dict
        Dictionary of trained models
    """
    models = {}

    # Logistic Regression
    lr = LogisticRegression(random_state=42)
    lr.fit(X_train, y_train)
    models['Logistic Regression'] = lr 

    # Decision Tree
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    models['Decision Tree'] = dt

    # Random Forest
    rf = RandomForestClassifier(random_state=42)
    rf.fit(X_train, y_train)
    models['Random Forest'] = rf

    # KNeighbors
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    models['KNeighbors'] = knn

    # SVM
    svm = SVC(random_state=42, probability=True)
    svm.fit(X_train, y_train)
    models['SVM'] = svm

    return models


def evaluate_models(models, X_train, X_test, y_train, y_test):
    """
    Evaluate all trained models
    
    :param models: dict
        Dictionary of trained models
    :param X_train, X_test: array
        Training and test features
    :param y_train, y_test: array
        Training and test labels

    Returns
    --------
    pandas.DataFrame
        Model comparsion results
    """

    results = []

    print('\nEvaluating models...')
    print('-' * 60)

    for name, model in models.items():
        # calculate the accuracy of prediction
        train_acc = model.score(X_train, y_train) * 100
        
        # calculate the accuracy of test
        test_acc = model.score(X_test, y_test) * 100

        # save in results
        results.append({
            'Model': name,
            'Train Accuracy': train_acc,
            'Test Accuracy': test_acc
        })

        print(f'{name:<25} Train: {train_acc:5.1f}% Test: {test_acc:5.1f}%')
    
    # create dataframe
    results_df = pd.DataFrame(results)
    return results_df
    
    # =============================================================================
    # Testing
    # =============================================================================
if __name__ == '__main__':
    """Test the training pipeline."""
    
    import os
    
    print("=" * 70)
    print("TRAINING MACHINE LEARNING MODELS")
    print("=" * 70)
    
    # Step 1: Load cleaned data
    print("\nStep 1: Loading cleaned data...")
    
    # Calculate correct path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    data_path = os.path.join(project_root, 'data', 'processed', 'diabetes_cleaned.csv')
    
    print(f"Looking for: {data_path}")
    
    # Check if file exists
    if not os.path.exists(data_path):
        print(f"✗ File not found!")
        print(f"\nPlease run this command first:")
        print(f"  python3 'Data processing/clean_data.py'")
        exit()
    
    # Load the data
    df = pd.read_csv(data_path) 
    print(f"✓ Loaded {len(df)} rows")
    
    # Step 2: Prepare data
    print("\nStep 2: Preparing data...")
    X_train, X_test, y_train, y_test, scaler = prepare_data(df)
    print(f"✓ Train set: {X_train.shape[0]} samples")
    print(f"✓ Test set:  {X_test.shape[0]} samples")
    print(f"✓ Features:  {X_train.shape[1]}")
    
     # Check diabetes rate in both sets
    train_diabetes_rate = y_train.mean() * 100
    test_diabetes_rate = y_test.mean() * 100
    print(f"✓ Train diabetes rate: {train_diabetes_rate:.1f}%")
    print(f"✓ Test diabetes rate:  {test_diabetes_rate:.1f}%")
    
    # Step 3: Train models
    print("\nStep 3: Training models...")
    models = train_all_models(X_train, y_train)
    print(f"\n✓ Trained {len(models)} models")
    
    # Step 4: Evaluate models
    print("\nStep 4: Evaluating models...")
    results = evaluate_models(models, X_train, X_test, y_train, y_test)
    
    print("\n" + "=" * 70)
    print("MODEL PERFORMANCE SUMMARY")
    print("=" * 70)
    print(results.to_string(index=False))
    
    # Step 5: Find best model
    print("\n" + "=" * 70)
    print("BEST MODEL")
    print("=" * 70)
    best_idx = results['Test Accuracy'].idxmax()
    best_model = results.loc[best_idx, 'Model']
    best_acc = results.loc[best_idx, 'Test Accuracy']
    print(f"\n🏆 Best Model: {best_model}")
    print(f"   Test Accuracy: {best_acc:.1f}%")
    
    # Check for overfitting
    best_train = results.loc[best_idx, 'Train Accuracy']
    overfit = best_train - best_acc
    if overfit > 10:
        print(f"   ⚠️  Overfitting detected: {overfit:.1f}% gap")
    else:
        print(f"   ✓ Good generalization: {overfit:.1f}% gap")
    
    # Step 6: Save results
    print("\n" + "=" * 70)
    print("SAVING RESULTS")
    print("=" * 70)
    results.to_csv('model_results.csv', index=False)
    print("✓ Saved results to model_results.csv")
    
    # Save models
    os.makedirs('../models', exist_ok=True)
    for name, model in models.items():
        filename = f"../models/{name.replace(' ', '_').lower()}.pkl"
        joblib.dump(model, filename)
    print(f"✓ Saved {len(models)} models to ../models/")
    
    print("\n" + "=" * 70)
    print("✓ TRAINING COMPLETE!")
    print("=" * 70)