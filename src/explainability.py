"""
explainability.py - Model Explainability and Interpretation

This module provides explainability tools for the heart disease prediction models:
1. Feature importance visualization from Random Forest
2. False negative analysis with medical risk context
3. Interpretation discussion for clinical relevance

Academic Discussion - Why Explainability Matters:

In medical AI, a model's prediction is only useful if clinicians can UNDERSTAND and TRUST it.
A "black box" model that says "Patient X has 85% risk" without explanation may be ignored
by doctors who need to make life-or-death decisions.

Feature importance helps answer: "WHICH patient characteristics contribute most to the
prediction?" This aligns AI outputs with medical knowledge:
- If the model says 'thalach' (max heart rate) is the top predictor, this matches
  medical literature showing that reduced exercise capacity indicates cardiac issues.
- If the model relies heavily on 'age', this aligns with the known correlation between
  aging and cardiovascular disease.

RANDOM FOREST FEATURE IMPORTANCE:
Random Forest computes feature importance via Mean Decrease in Impurity (MDI):
- For each feature, sum the reduction in Gini impurity across all trees where
  that feature is used for splitting.
- Features that consistently create "purer" splits (better class separation)
  get higher importance scores.
- Limitation: MDI can be biased toward high-cardinality features.

FALSE NEGATIVE ANALYSIS:
False negatives in heart disease prediction represent patients who HAVE the disease
but are classified as healthy. Analyzing these cases reveals:
- Feature patterns the model struggles with (edge cases)
- Potential subpopulations where the model underperforms
- Clinical scenarios requiring additional screening
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend (no GUI required)
import matplotlib.pyplot as plt


def plot_feature_importance(model, feature_names, save_path, top_n=13):
    """
    Generate and save a horizontal bar chart of feature importances.

    Uses the Random Forest's built-in feature_importances_ attribute,
    which is calculated using Mean Decrease in Impurity (Gini importance).

    Parameters:
        model: Trained Random Forest model.
        feature_names (list): List of feature names.
        save_path (str): Path to save the figure.
        top_n (int): Number of top features to display.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]

    # Feature name mapping for readability
    feature_descriptions = {
        'age': 'Age',
        'sex': 'Sex (1=Male, 0=Female)',
        'cp': 'Chest Pain Type',
        'trestbps': 'Resting Blood Pressure',
        'chol': 'Serum Cholesterol',
        'fbs': 'Fasting Blood Sugar > 120',
        'restecg': 'Resting ECG Results',
        'thalach': 'Max Heart Rate Achieved',
        'exang': 'Exercise-Induced Angina',
        'oldpeak': 'ST Depression (Exercise)',
        'slope': 'Slope of Peak ST Segment',
        'ca': 'Number of Major Vessels',
        'thal': 'Thalassemia Type'
    }

    display_names = [feature_descriptions.get(f, f) for f in sorted_features]

    plt.figure(figsize=(12, 8))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(sorted_features)))

    bars = plt.barh(range(len(sorted_features)), sorted_importances,
                    color=colors, edgecolor='white', linewidth=0.5)

    plt.yticks(range(len(sorted_features)), display_names, fontsize=11)
    plt.xlabel('Feature Importance (Mean Decrease in Impurity)', fontsize=12)
    plt.title('Random Forest Feature Importance - Heart Disease Prediction',
              fontsize=14, fontweight='bold')

    # Add value labels
    for bar, importance in zip(bars, sorted_importances):
        plt.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2.,
                 f'{importance:.3f}', ha='left', va='center', fontsize=10)

    plt.gca().invert_yaxis()  # Highest importance at top
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[INFO] Feature importance chart saved: {save_path}")

    # Print interpretation
    print("\n[INTERPRETATION] Feature Importance Analysis:")
    for i, (feat, imp) in enumerate(zip(sorted_features, sorted_importances), 1):
        desc = feature_descriptions.get(feat, feat)
        print(f"  {i}. {desc} ({feat}): {imp:.4f}")

    return dict(zip(sorted_features, sorted_importances.tolist()))


def analyze_false_negatives(model, X_test, y_test, feature_names, scaler=None):
    """
    Analyze false negative predictions in the medical context.

    Academic Note:
    False Negatives (FN) in heart disease prediction are the most critical errors:
    - The patient HAS heart disease but the model predicts "No Disease"
    - This could lead to: missed treatment, disease progression, potential death
    - Medical systems often prefer higher false positive rates (over-screening)
      over any false negatives (missed diagnoses)

    This analysis examines:
    1. How many FN cases exist in the test set
    2. Average feature values of FN cases vs correctly predicted positives
    3. What characteristics make these cases harder to predict

    Parameters:
        model: Trained classifier.
        X_test (np.ndarray): Scaled test features.
        y_test (pd.Series): True labels.
        feature_names (list): Feature names.
        scaler: Fitted StandardScaler (optional, for inverse transform).

    Returns:
        dict: Analysis results.
    """
    y_pred = model.predict(X_test)
    y_test_arr = np.array(y_test)

    # Identify false negatives: actual=1 (disease), predicted=0 (no disease)
    fn_mask = (y_test_arr == 1) & (y_pred == 0)
    # True positives: actual=1, predicted=1
    tp_mask = (y_test_arr == 1) & (y_pred == 1)

    fn_count = fn_mask.sum()
    tp_count = tp_mask.sum()
    total_positive = (y_test_arr == 1).sum()

    print("\n" + "=" * 60)
    print("FALSE NEGATIVE ANALYSIS (Medical Risk Context)")
    print("=" * 60)

    print(f"\n  Total disease cases in test set: {total_positive}")
    print(f"  Correctly detected (True Positives): {tp_count}")
    print(f"  MISSED cases (False Negatives): {fn_count}")
    print(f"  Detection rate (Recall): {tp_count / total_positive:.2%}")

    if fn_count > 0:
        # Get the feature values for FN and TP cases
        X_fn = X_test[fn_mask]
        X_tp = X_test[tp_mask]

        # If scaler is available, inverse transform for interpretable values
        if scaler is not None:
            X_fn_orig = scaler.inverse_transform(X_fn)
            X_tp_orig = scaler.inverse_transform(X_tp)
        else:
            X_fn_orig = X_fn
            X_tp_orig = X_tp

        fn_df = pd.DataFrame(X_fn_orig, columns=feature_names)
        tp_df = pd.DataFrame(X_tp_orig, columns=feature_names)

        print(f"\n  Comparing False Negatives vs True Positives (mean values):")
        print(f"  {'Feature':<15} {'FN Mean':<12} {'TP Mean':<12} {'Difference':<12}")
        print(f"  {'-' * 51}")

        for feat in feature_names:
            fn_mean = fn_df[feat].mean()
            tp_mean = tp_df[feat].mean()
            diff = fn_mean - tp_mean
            marker = " ←" if abs(diff) > 0.5 * tp_df[feat].std() else ""
            print(f"  {feat:<15} {fn_mean:<12.2f} {tp_mean:<12.2f} {diff:<+12.2f}{marker}")

        print(f"\n  [INSIGHT] Features marked with '←' show notable differences between")
        print(f"  missed cases and detected cases. These features represent 'edge cases'")
        print(f"  where patients have atypical presentations of heart disease.")

        print(f"\n  [CLINICAL NOTE] False negatives often occur in patients with:")
        print(f"  - Atypical chest pain patterns (cp values closer to healthy patients)")
        print(f"  - Higher-than-expected max heart rate (masking cardiac issues)")
        print(f"  - Lower ST depression (less obvious exercise-induced changes)")
        print(f"  Recommendation: These borderline patients should receive additional")
        print(f"  diagnostic tests (e.g., cardiac catheterization, stress echo).")
    else:
        print("\n  [EXCELLENT] No false negatives detected! All disease cases were identified.")

    return {
        'false_negative_count': int(fn_count),
        'true_positive_count': int(tp_count),
        'total_positive': int(total_positive),
        'recall': float(tp_count / total_positive) if total_positive > 0 else 0.0
    }


def run_explainability(training_results, preprocessed_data, figures_dir):
    """
    Execute the full explainability analysis.

    Parameters:
        training_results (dict): Output from training pipeline.
        preprocessed_data (dict): Output from preprocessing pipeline.
        figures_dir (str): Directory for saving figures.

    Returns:
        dict: Explainability analysis results.
    """
    X_test = preprocessed_data['X_test']
    y_test = preprocessed_data['y_test']
    feature_names = preprocessed_data['feature_names']
    scaler = preprocessed_data['scaler']

    print("\n" + "=" * 60)
    print("STEP 4: MODEL EXPLAINABILITY")
    print("=" * 60)

    results = {}

    # Use the tuned Random Forest for explainability (best model)
    if 'Random Forest (Tuned)' in training_results:
        rf_model = training_results['Random Forest (Tuned)']['model']
        model_name = 'Random Forest (Tuned)'
    else:
        rf_model = training_results['Random Forest']['model']
        model_name = 'Random Forest'

    # 1. Feature Importance
    print(f"\n--- Feature Importance ({model_name}) ---")
    importance_dict = plot_feature_importance(
        rf_model, feature_names,
        os.path.join(figures_dir, 'feature_importance.png')
    )
    results['feature_importance'] = importance_dict

    # 2. False Negative Analysis
    print(f"\n--- False Negative Analysis ({model_name}) ---")
    fn_analysis = analyze_false_negatives(
        rf_model, X_test, y_test, feature_names, scaler
    )
    results['false_negative_analysis'] = fn_analysis

    # 3. Also analyze Logistic Regression false negatives for comparison
    if 'Logistic Regression' in training_results:
        print(f"\n--- False Negative Analysis (Logistic Regression) ---")
        lr_model = training_results['Logistic Regression']['model']
        fn_analysis_lr = analyze_false_negatives(
            lr_model, X_test, y_test, feature_names, scaler
        )
        results['false_negative_analysis_lr'] = fn_analysis_lr

    print("\n[INFO] Explainability analysis complete!")
    return results
