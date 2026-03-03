"""
preprocessing.py - Data Loading, Cleaning, and Feature Engineering

This module handles all data preprocessing steps for the Heart Disease prediction pipeline:
1. Loading and validating the dataset
2. Handling missing values (median for numeric, mode for categorical)
3. Feature scaling using StandardScaler
4. Stratified train-test split
5. Correlation heatmap visualization

Academic Note:
- Preprocessing is critical in ML pipelines because raw data often contains noise,
  missing values, and features at different scales. StandardScaler transforms features
  to have zero mean and unit variance, which is essential for algorithms like Logistic
  Regression that are sensitive to feature magnitudes. Tree-based models like Random
  Forest are scale-invariant, but scaling ensures consistency across all models.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend (no GUI required)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib


def load_data(data_path):
    """
    Load the heart disease dataset from a CSV file.

    Parameters:
        data_path (str): Path to the heart.csv file.

    Returns:
        pd.DataFrame: Loaded dataset.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If required columns are missing.
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    df = pd.read_csv(data_path)

    # Expected columns in the UCI Heart Disease dataset
    expected_columns = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
        'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
    ]

    missing_cols = set(expected_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns in dataset: {missing_cols}")

    print(f"[INFO] Dataset loaded successfully: {df.shape[0]} samples, {df.shape[1]} features")
    print(f"[INFO] Target distribution:\n{df['target'].value_counts().to_string()}")

    return df


def handle_missing_values(df):
    """
    Handle missing values in the dataset.

    Strategy:
    - Numeric columns: impute with median (robust to outliers)
    - Categorical columns: impute with mode (most frequent value)

    Academic Note:
    Median imputation is preferred over mean for medical datasets because
    medical measurements (e.g., cholesterol, blood pressure) often have
    outliers that would skew the mean. Mode imputation preserves the most
    common category for discrete features.

    Parameters:
        df (pd.DataFrame): Input dataset.

    Returns:
        pd.DataFrame: Dataset with missing values handled.
    """
    df = df.copy()

    # Replace common placeholders for missing values
    df.replace('?', np.nan, inplace=True)
    df.replace(-1, np.nan, inplace=True)

    missing_before = df.isnull().sum().sum()

    if missing_before > 0:
        print(f"[INFO] Found {missing_before} missing values. Imputing...")

        for col in df.columns:
            if df[col].isnull().sum() > 0:
                if df[col].dtype in ['float64', 'int64']:
                    # Numeric: fill with median (robust to outliers)
                    median_val = df[col].median()
                    df[col].fillna(median_val, inplace=True)
                    print(f"  - {col}: filled with median = {median_val}")
                else:
                    # Categorical: fill with mode (most frequent)
                    mode_val = df[col].mode()[0]
                    df[col].fillna(mode_val, inplace=True)
                    print(f"  - {col}: filled with mode = {mode_val}")
    else:
        print("[INFO] No missing values found in the dataset.")

    return df


def split_data(df, test_size=0.2, random_state=42):
    """
    Split the dataset into training and testing sets using stratified sampling.

    Academic Note:
    Stratified splitting ensures that the proportion of positive (disease) and
    negative (no disease) cases is preserved in both train and test sets.
    This is crucial for medical datasets where class imbalance can lead to
    biased model evaluation. An 80/20 split is standard practice, providing
    enough data for training while retaining sufficient test samples for
    reliable evaluation.

    Parameters:
        df (pd.DataFrame): Preprocessed dataset.
        test_size (float): Fraction of data for testing (default 0.2).
        random_state (int): Random seed for reproducibility.

    Returns:
        tuple: (X_train, X_test, y_train, y_test, feature_names)
    """
    # Separate features (X) and target (y)
    X = df.drop('target', axis=1)
    y = df['target']
    feature_names = X.columns.tolist()

    # Stratified split preserves class distribution in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # Ensures proportional class representation
    )

    print(f"[INFO] Train set: {X_train.shape[0]} samples | Test set: {X_test.shape[0]} samples")
    print(f"[INFO] Train target distribution:\n{y_train.value_counts().to_string()}")
    print(f"[INFO] Test target distribution:\n{y_test.value_counts().to_string()}")

    return X_train, X_test, y_train, y_test, feature_names


def scale_features(X_train, X_test, save_dir=None):
    """
    Scale features using StandardScaler (z-score normalization).

    Academic Note:
    StandardScaler transforms each feature to have mean=0 and std=1:
        z = (x - mean) / std

    Why this matters:
    - Logistic Regression uses gradient descent, which converges faster when
      features are on similar scales. Without scaling, features with larger
      magnitudes (e.g., cholesterol ~200-400) would dominate the gradient
      updates over smaller features (e.g., fbs 0-1).
    - Random Forest is scale-invariant because it uses decision thresholds,
      not distances. However, we scale for consistency in comparative analysis.

    IMPORTANT: The scaler is fit ONLY on training data to prevent data leakage.
    Test data is transformed using the training statistics.

    Parameters:
        X_train (pd.DataFrame or np.ndarray): Training features.
        X_test (pd.DataFrame or np.ndarray): Testing features.
        save_dir (str, optional): Directory to save the fitted scaler.

    Returns:
        tuple: (X_train_scaled, X_test_scaled, scaler)
    """
    scaler = StandardScaler()

    # Fit on training data only (preventing data leakage)
    X_train_scaled = scaler.fit_transform(X_train)

    # Transform test data using training statistics
    X_test_scaled = scaler.transform(X_test)

    # Save scaler for CLI predictions
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        scaler_path = os.path.join(save_dir, 'scaler.joblib')
        joblib.dump(scaler, scaler_path)
        print(f"[INFO] Scaler saved to: {scaler_path}")

    print("[INFO] Feature scaling complete (StandardScaler: mean=0, std=1)")

    return X_train_scaled, X_test_scaled, scaler


def generate_correlation_heatmap(df, save_path):
    """
    Generate and save a correlation heatmap of all features.

    Academic Note:
    Pearson correlation measures linear relationships between features.
    - Values near +1 indicate strong positive correlation
    - Values near -1 indicate strong negative correlation
    - Values near 0 indicate no linear correlation

    In heart disease prediction, we expect:
    - 'cp' (chest pain type) to correlate positively with target
    - 'thalach' (max heart rate) to correlate positively with target
    - 'exang' (exercise-induced angina) to correlate negatively with target
    - High inter-feature correlation may indicate multicollinearity

    Parameters:
        df (pd.DataFrame): Dataset with all features and target.
        save_path (str): Path to save the heatmap image.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(14, 10))
    correlation_matrix = df.corr()

    # Use diverging colormap for clear positive/negative distinction
    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt='.2f',
        cmap='RdBu_r',
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={'label': 'Correlation Coefficient'}
    )

    plt.title('Feature Correlation Heatmap - Heart Disease Dataset', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[INFO] Correlation heatmap saved to: {save_path}")

    # Print top correlations with target for quick insight
    target_corr = correlation_matrix['target'].drop('target').sort_values(ascending=False)
    print("\n[INFO] Top feature correlations with target (heart disease):")
    for feat, corr_val in target_corr.items():
        direction = "positive" if corr_val > 0 else "negative"
        print(f"  - {feat}: {corr_val:.3f} ({direction})")


def run_preprocessing(data_path, save_dir=None, figures_dir=None):
    """
    Execute the complete preprocessing pipeline.

    This function orchestrates:
    1. Data loading and validation
    2. Missing value handling
    3. Correlation visualization
    4. Train-test splitting (80/20, stratified)
    5. Feature scaling

    Parameters:
        data_path (str): Path to heart.csv.
        save_dir (str, optional): Directory to save scaler model.
        figures_dir (str, optional): Directory to save plots.

    Returns:
        dict: Contains all preprocessed data and metadata.
    """
    print("=" * 60)
    print("STEP 1: DATA PREPROCESSING")
    print("=" * 60)

    # 1. Load data
    df = load_data(data_path)

    # 2. Handle missing values
    df = handle_missing_values(df)

    # 3. Generate correlation heatmap
    if figures_dir:
        heatmap_path = os.path.join(figures_dir, 'correlation_heatmap.png')
        generate_correlation_heatmap(df, heatmap_path)

    # 4. Split data (stratified)
    X_train, X_test, y_train, y_test, feature_names = split_data(df)

    # 5. Scale features
    X_train_scaled, X_test_scaled, scaler = scale_features(
        X_train, X_test, save_dir=save_dir
    )

    print("\n[INFO] Preprocessing complete!")

    return {
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'feature_names': feature_names,
        'scaler': scaler,
        'df': df  # Original dataframe for EDA
    }
