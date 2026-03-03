"""
train.py - Model Training Pipeline

This module orchestrates the training process:
1. Training individual models on preprocessed data
2. 5-fold cross-validation for robust performance estimation
3. Model persistence using joblib

Academic Note on Cross-Validation:
Standard train-test split gives a single performance estimate that may be
unreliable due to the particular data split. K-fold cross-validation provides
K different estimates, giving us a mean and standard deviation of performance.
This is especially important for small datasets like UCI Heart Disease (303 samples)
where a single unfortunate split could be misleading.

5-fold is standard because:
- It balances bias and variance of the performance estimate
- 10-fold can have high variance for small datasets
- 5-fold is computationally efficient while still reliable
"""

import os
import numpy as np
import joblib
from sklearn.model_selection import cross_val_score

from src.models import (
    build_logistic_regression,
    build_random_forest,
    build_tuned_random_forest
)


def train_model(model, X_train, y_train):
    """
    Train a model on the training data.

    Parameters:
        model: Scikit-learn estimator instance.
        X_train (np.ndarray): Scaled training features.
        y_train (pd.Series): Training labels.

    Returns:
        model: Trained model.
    """
    model.fit(X_train, y_train)

    # Calculate training accuracy to check for underfitting
    train_accuracy = model.score(X_train, y_train)
    print(f"[INFO] Training accuracy: {train_accuracy:.4f}")

    return model


def cross_validate_model(model, X, y, cv=5):
    """
    Perform k-fold cross-validation and return detailed results.

    Academic Note:
    Cross-validation provides a more robust estimate of model performance
    than a single train-test split. The model is trained K times, each time
    on (K-1)/K of the data, and tested on the remaining 1/K. The mean score
    estimates expected performance on unseen data, and the standard deviation
    indicates how sensitive the model is to the particular data split.

    For medical applications, low standard deviation is desirable as it
    indicates consistent performance across different patient populations.

    Parameters:
        model: Scikit-learn estimator (unfitted or fitted).
        X (np.ndarray): Feature matrix.
        y (pd.Series): Labels.
        cv (int): Number of folds (default: 5).

    Returns:
        dict: Cross-validation scores and statistics.
    """
    # Compute accuracy scores across K folds
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')

    results = {
        'cv_scores': cv_scores.tolist(),
        'cv_mean': float(np.mean(cv_scores)),
        'cv_std': float(np.std(cv_scores)),
        'cv_min': float(np.min(cv_scores)),
        'cv_max': float(np.max(cv_scores))
    }

    print(f"[INFO] {cv}-Fold Cross-Validation Results:")
    print(f"  - Scores: {[f'{s:.4f}' for s in cv_scores]}")
    print(f"  - Mean: {results['cv_mean']:.4f} (+/- {results['cv_std']:.4f})")
    print(f"  - Range: [{results['cv_min']:.4f}, {results['cv_max']:.4f}]")

    return results


def save_model(model, save_path):
    """
    Save a trained model to disk using joblib.

    Academic Note:
    joblib is preferred over pickle for scikit-learn models because it
    efficiently handles large numpy arrays that are common in trained models
    (e.g., Random Forest stores arrays of feature importances, tree structures).

    Parameters:
        model: Trained scikit-learn model.
        save_path (str): Path to save the model file.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(model, save_path)
    print(f"[INFO] Model saved to: {save_path}")


def run_training_pipeline(preprocessed_data, models_dir, figures_dir):
    """
    Execute the full training pipeline for all models.

    Pipeline Steps:
    1. Train Logistic Regression (baseline)
    2. Train default Random Forest
    3. Train tuned Random Forest (GridSearchCV)
    4. Cross-validate all models
    5. Save the best model

    Parameters:
        preprocessed_data (dict): Output from preprocessing.run_preprocessing().
        models_dir (str): Directory to save trained models.
        figures_dir (str): Directory to save figures.

    Returns:
        dict: Trained models and their cross-validation results.
    """
    X_train = preprocessed_data['X_train']
    X_test = preprocessed_data['X_test']
    y_train = preprocessed_data['y_train']
    y_test = preprocessed_data['y_test']

    print("\n" + "=" * 60)
    print("STEP 2: MODEL TRAINING")
    print("=" * 60)

    results = {}

    # --- Model 1: Logistic Regression ---
    print("\n--- Training Logistic Regression ---")
    lr_model = build_logistic_regression()
    lr_model = train_model(lr_model, X_train, y_train)
    lr_cv = cross_validate_model(lr_model, X_train, y_train, cv=5)

    results['Logistic Regression'] = {
        'model': lr_model,
        'cv_results': lr_cv,
        'train_score': float(lr_model.score(X_train, y_train)),
        'val_score': lr_cv['cv_mean']
    }

    # --- Model 2: Random Forest (Default) ---
    print("\n--- Training Random Forest (Default) ---")
    rf_model = build_random_forest()
    rf_model = train_model(rf_model, X_train, y_train)
    rf_cv = cross_validate_model(rf_model, X_train, y_train, cv=5)

    results['Random Forest'] = {
        'model': rf_model,
        'cv_results': rf_cv,
        'train_score': float(rf_model.score(X_train, y_train)),
        'val_score': rf_cv['cv_mean']
    }

    # --- Model 3: Random Forest (Tuned with GridSearchCV) ---
    print("\n--- Training Random Forest (GridSearchCV Tuning) ---")
    rf_tuned, best_params, grid_search = build_tuned_random_forest(
        X_train, y_train, cv=5
    )
    rf_tuned_cv = cross_validate_model(rf_tuned, X_train, y_train, cv=5)

    results['Random Forest (Tuned)'] = {
        'model': rf_tuned,
        'cv_results': rf_tuned_cv,
        'best_params': best_params,
        'grid_search': grid_search,
        'train_score': float(rf_tuned.score(X_train, y_train)),
        'val_score': rf_tuned_cv['cv_mean']
    }

    # --- Determine and Save Best Model ---
    best_model_name = max(results.keys(), key=lambda k: results[k]['val_score'])
    best_model = results[best_model_name]['model']

    print(f"\n[INFO] Best model: {best_model_name} "
          f"(CV accuracy: {results[best_model_name]['val_score']:.4f})")

    save_model(best_model, os.path.join(models_dir, 'best_model.joblib'))

    # Also save individual models for comparison
    save_model(lr_model, os.path.join(models_dir, 'logistic_regression.joblib'))
    save_model(rf_model, os.path.join(models_dir, 'random_forest.joblib'))
    save_model(rf_tuned, os.path.join(models_dir, 'random_forest_tuned.joblib'))

    print("\n[INFO] Training pipeline complete!")
    return results
