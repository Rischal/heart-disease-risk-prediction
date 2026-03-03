"""
evaluate.py - Model Evaluation and Visualization

This module computes comprehensive evaluation metrics and generates publication-quality
visualizations for comparing model performance.

Metrics Computed:
- Accuracy: Overall correctness (TP + TN) / Total
- Precision: Of predicted positives, how many are truly positive? TP / (TP + FP)
- Recall (Sensitivity): Of actual positives, how many are detected? TP / (TP + FN)
- F1-Score: Harmonic mean of precision and recall, balances both
- ROC-AUC: Area under the Receiver Operating Characteristic curve

Academic Note - Why Recall Matters in Medical Prediction:
In heart disease prediction, a FALSE NEGATIVE is far more dangerous than a false positive.
- False Negative: Patient HAS heart disease but is classified as healthy → missed diagnosis,
  potentially fatal outcome, delayed treatment.
- False Positive: Patient is healthy but classified as at-risk → unnecessary tests, anxiety,
  but NO life-threatening consequence.

Therefore, RECALL (sensitivity) is the most critical metric in medical diagnosis.
A model with 95% accuracy but only 70% recall is WORSE for clinical use than a model
with 88% accuracy but 95% recall, because the latter catches more actual disease cases.

The F1-score provides a balance, but in deployment, clinicians would prefer to
optimize for recall even at the cost of some precision.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend (no GUI required)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve,
    classification_report, auc
)
from sklearn.model_selection import learning_curve, cross_val_score


def compute_metrics(model, X_test, y_test, model_name="Model"):
    """
    Compute comprehensive evaluation metrics for a trained model.

    Parameters:
        model: Trained scikit-learn classifier.
        X_test (np.ndarray): Scaled test features.
        y_test (pd.Series): True test labels.
        model_name (str): Name of the model for display.

    Returns:
        dict: Dictionary containing all computed metrics.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]  # Probability of positive class

    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred)),
        'recall': float(recall_score(y_test, y_pred)),
        'f1_score': float(f1_score(y_test, y_pred)),
        'roc_auc': float(roc_auc_score(y_test, y_prob)),
    }

    print(f"\n[METRICS] {model_name}:")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}  ← Critical for medical diagnosis")
    print(f"  F1-Score:  {metrics['f1_score']:.4f}")
    print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")

    print(f"\n  Classification Report ({model_name}):")
    print(classification_report(y_test, y_pred, target_names=['No Disease', 'Disease']))

    return metrics


def plot_confusion_matrix(model, X_test, y_test, model_name, save_path):
    """
    Generate and save an enhanced confusion matrix heatmap.

    Academic Note:
    The confusion matrix shows four outcomes:
    - True Negative (TN): Correctly predicted No Disease
    - False Positive (FP): Incorrectly predicted Disease (Type I error)
    - False Negative (FN): Incorrectly predicted No Disease (Type II error) ← DANGEROUS
    - True Positive (TP): Correctly predicted Disease

    In medical contexts, minimizing FN (bottom-left cell) is the priority.

    Parameters:
        model: Trained classifier.
        X_test (np.ndarray): Test features.
        y_test (pd.Series): True labels.
        model_name (str): Model identifier.
        save_path (str): Path to save the figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    total = cm.sum()

    # Create annotations with both count and percentage
    annotations = np.array([
        [f'{cm[i][j]}\n({cm[i][j]/total*100:.1f}%)' for j in range(2)]
        for i in range(2)
    ])

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=annotations, fmt='', cmap='Blues',
        xticklabels=['No Disease', 'Disease'],
        yticklabels=['No Disease', 'Disease'],
        annot_kws={'size': 14, 'fontweight': 'bold'},
        linewidths=2, linecolor='white',
        cbar_kws={'label': 'Count'}, ax=ax
    )
    ax.set_xlabel('Predicted Label', fontsize=13)
    ax.set_ylabel('True Label', fontsize=13)
    ax.set_title(f'Confusion Matrix — {model_name}', fontsize=14, fontweight='bold')

    # Add quadrant labels
    ax.text(0.5, -0.18,
            'TN (top-left) | FP (top-right) | FN (bottom-left) ← Critical | TP (bottom-right)',
            ha='center', va='top', fontsize=9, style='italic',
            transform=ax.transAxes, color='#555555')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[INFO] Confusion matrix saved: {save_path}")


def plot_roc_curves(models_dict, X_test, y_test, save_path):
    """
    Plot ROC curves for all models on a single figure for comparison.

    Academic Note:
    The ROC curve plots True Positive Rate (Recall) vs False Positive Rate
    at various classification thresholds. A perfect classifier hugs the
    top-left corner (AUC = 1.0). The diagonal line represents random
    guessing (AUC = 0.5).

    ROC-AUC is threshold-independent, making it useful for comparing models
    regardless of the classification threshold chosen for deployment.

    Parameters:
        models_dict (dict): {model_name: trained_model}
        X_test (np.ndarray): Test features.
        y_test (pd.Series): True labels.
        save_path (str): Path to save the figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = ['#2196F3', '#4CAF50', '#FF5722']
    alphas = [0.12, 0.10, 0.08]

    for (name, model), color, alpha in zip(models_dict.items(), colors, alphas):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, thresholds = roc_curve(y_test, y_prob)
        roc_auc = roc_auc_score(y_test, y_prob)

        ax.plot(fpr, tpr, color=color, linewidth=2.5,
                label=f'{name} (AUC = {roc_auc:.3f})')
        ax.fill_between(fpr, tpr, alpha=alpha, color=color)

    # Random classifier baseline
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.2, alpha=0.5, label='Random (AUC = 0.500)')

    ax.set_xlabel('False Positive Rate', fontsize=13)
    ax.set_ylabel('True Positive Rate (Recall)', fontsize=13)
    ax.set_title('ROC Curve Comparison — Logistic Regression vs Random Forest',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[INFO] ROC curve comparison saved: {save_path}")


def plot_precision_recall_curves(models_dict, X_test, y_test, save_path):
    """
    Plot Precision-Recall curves for all models.

    Academic Note:
    The Precision-Recall curve is especially informative for imbalanced
    datasets. Unlike ROC, it focuses on the positive class performance.
    - High area under PR curve = good precision AND recall
    - Useful when the cost of false negatives is high (medical diagnosis)

    Parameters:
        models_dict (dict): {model_name: trained_model}
        X_test (np.ndarray): Test features.
        y_test (pd.Series): True labels.
        save_path (str): Path to save the figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = ['#2196F3', '#4CAF50', '#FF5722']

    for (name, model), color in zip(models_dict.items(), colors):
        y_prob = model.predict_proba(X_test)[:, 1]
        precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)
        pr_auc = auc(recall_vals, precision_vals)

        ax.plot(recall_vals, precision_vals, color=color, linewidth=2.5,
                label=f'{name} (PR-AUC = {pr_auc:.3f})')

    # Baseline: proportion of positive class
    baseline = np.mean(y_test)
    ax.axhline(y=baseline, color='gray', linestyle='--', linewidth=1,
               alpha=0.6, label=f'Baseline ({baseline:.2f})')

    ax.set_xlabel('Recall (Sensitivity)', fontsize=13)
    ax.set_ylabel('Precision', fontsize=13)
    ax.set_title('Precision-Recall Curve Comparison', fontsize=14, fontweight='bold')
    ax.legend(loc='lower left', fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([0, 1.05])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[INFO] Precision-Recall curve saved: {save_path}")


def plot_overfitting_comparison(training_results, save_path):
    """
    Plot train vs validation scores to visualize overfitting.

    Academic Note on Overfitting:
    - If train score >> validation score → OVERFITTING (model memorizes training data)
    - If train score ≈ validation score (both low) → UNDERFITTING (model too simple)
    - If train score ≈ validation score (both high) → GOOD FIT

    Logistic Regression typically shows similar train/val scores (underfitting risk).
    Default Random Forest often shows perfect train scores (overfitting risk).
    Tuned Random Forest should balance between the two.

    This is a direct visualization of the BIAS-VARIANCE TRADEOFF:
    - High bias (underfitting) → both scores low
    - High variance (overfitting) → large gap between train and val scores

    Parameters:
        training_results (dict): Results from training pipeline.
        save_path (str): Path to save the figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    model_names = list(training_results.keys())
    train_scores = [training_results[name]['train_score'] for name in model_names]
    val_scores = [training_results[name]['val_score'] for name in model_names]

    x = np.arange(len(model_names))
    width = 0.3

    fig, ax = plt.subplots(figsize=(12, 7))

    bars_train = ax.bar(x - width / 2, train_scores, width,
                        label='Training Score', color='#2196F3', alpha=0.85,
                        edgecolor='white', linewidth=1.5)
    bars_val = ax.bar(x + width / 2, val_scores, width,
                      label='Validation Score (CV Mean)', color='#FF9800', alpha=0.85,
                      edgecolor='white', linewidth=1.5)

    # Add value labels on bars
    for bar in bars_train:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height + 0.008,
                f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    for bar in bars_val:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height + 0.008,
                f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Add gap annotations
    for i, name in enumerate(model_names):
        gap = train_scores[i] - val_scores[i]
        mid_y = (train_scores[i] + val_scores[i]) / 2
        if gap > 0.05:
            ax.annotate(f'Gap: {gap:.3f}', xy=(i, mid_y),
                        fontsize=9, ha='center', color='#D32F2F', fontweight='bold')

    ax.set_xlabel('Model', fontsize=13)
    ax.set_ylabel('Accuracy Score', fontsize=13)
    ax.set_title('Overfitting Analysis: Training vs Validation Score',
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=11)
    ax.legend(fontsize=11, framealpha=0.9)

    # Dynamic y-axis based on actual data
    all_scores = train_scores + val_scores
    y_min = max(0, min(all_scores) - 0.1)
    y_max = min(1.05, max(all_scores) + 0.08)
    ax.set_ylim(y_min, y_max)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Add annotation for overfitting interpretation
    ax.text(0.5, -0.12,
            'Large gap = Overfitting | Similar low scores = Underfitting | Similar high scores = Good fit',
            ha='center', va='top', fontsize=9, style='italic',
            transform=ax.transAxes, color='#777777')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[INFO] Overfitting comparison saved: {save_path}")


def plot_model_comparison(all_metrics, save_path):
    """
    Plot a grouped bar chart comparing all models across multiple metrics.

    Academic Note:
    A single metric cannot capture all aspects of model quality. This
    visualization enables direct comparison across accuracy, precision,
    recall, F1, and AUC simultaneously:
    - High accuracy but low recall → dangerous in medical context
    - High recall but low precision → many false alarms
    - High AUC → good discrimination regardless of threshold

    Parameters:
        all_metrics (dict): {model_name: {metric_name: value}}
        save_path (str): Path to save the figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    metric_names = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
    display_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    model_names = list(all_metrics.keys())

    fig, ax = plt.subplots(figsize=(14, 7))

    x = np.arange(len(display_names))
    n_models = len(model_names)
    width = 0.22
    colors = ['#2196F3', '#4CAF50', '#FF5722']

    for i, (model_name, color) in enumerate(zip(model_names, colors)):
        values = [all_metrics[model_name][m] for m in metric_names]
        offset = (i - n_models / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=model_name,
                      color=color, alpha=0.85, edgecolor='white', linewidth=1.5)

        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.008,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8,
                    fontweight='bold', rotation=0)

    ax.set_xlabel('Metric', fontsize=13)
    ax.set_ylabel('Score', fontsize=13)
    ax.set_title('Model Performance Comparison — All Metrics',
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(display_names, fontsize=11)
    ax.legend(fontsize=10, framealpha=0.9, loc='lower right')
    ax.set_ylim(0, 1.12)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Add horizontal line at 0.5 (random baseline)
    ax.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5, linewidth=1)
    ax.text(len(display_names) - 0.5, 0.51, 'Random baseline',
            fontsize=8, color='gray', ha='right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[INFO] Model comparison chart saved: {save_path}")


def plot_cv_comparison(training_results, save_path):
    """
    Plot cross-validation score distributions for all models using box plots.

    Academic Note:
    A single accuracy number can be misleading. Cross-validation provides
    K different performance estimates. Box plots reveal:
    - Median performance (central line)
    - Consistency (box size — smaller is better)
    - Worst-case performance (whisker endpoints)
    - Whether differences between models are statistically meaningful

    Parameters:
        training_results (dict): Training results containing CV scores.
        save_path (str): Path to save the figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 7))

    model_names = list(training_results.keys())
    cv_data = [training_results[name]['cv_results']['cv_scores'] for name in model_names]
    colors = ['#2196F3', '#4CAF50', '#FF5722']

    bp = ax.boxplot(cv_data, labels=model_names, patch_artist=True,
                    widths=0.5, showmeans=True,
                    meanprops=dict(marker='D', markerfacecolor='white',
                                   markeredgecolor='black', markersize=8),
                    medianprops=dict(color='black', linewidth=2),
                    whiskerprops=dict(linewidth=1.5),
                    capprops=dict(linewidth=1.5))

    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # Add individual data points
    for i, (scores, color) in enumerate(zip(cv_data, colors)):
        jitter = np.random.normal(0, 0.04, len(scores))
        ax.scatter([i + 1 + j for j in jitter], scores,
                   color=color, alpha=0.6, s=60, zorder=5,
                   edgecolor='white', linewidth=1)

    # Add mean annotations
    for i, name in enumerate(model_names):
        mean_val = np.mean(cv_data[i])
        std_val = np.std(cv_data[i])
        ax.text(i + 1, max(cv_data[i]) + 0.02,
                f'μ={mean_val:.3f}\nσ={std_val:.3f}',
                ha='center', fontsize=9, fontweight='bold')

    ax.set_ylabel('Accuracy Score', fontsize=13)
    ax.set_title('Cross-Validation Score Distribution (5-Fold)',
                 fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Legend for mean marker
    ax.plot([], [], 'D', color='white', markeredgecolor='black',
            markersize=8, label='Mean')
    ax.legend(fontsize=10, loc='lower right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[INFO] CV comparison chart saved: {save_path}")


def plot_learning_curves(models_dict, X_train, y_train, save_path):
    """
    Plot learning curves showing train vs validation accuracy as training size increases.

    Academic Note:
    Learning curves are one of the most informative diagnostic tools:
    - OVERFITTING: Train score stays high, validation score stays low
      → Model needs more data or regularization
    - UNDERFITTING: Both scores are low and converging
      → Model is too simple, needs more features or complexity
    - GOOD FIT: Both scores converge at a high value
      → Model generalizes well

    Parameters:
        models_dict (dict): {model_name: trained_model}
        X_train (np.ndarray): Training features.
        y_train: Training labels.
        save_path (str): Path to save the figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    n_models = len(models_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 6))
    if n_models == 1:
        axes = [axes]

    colors = ['#2196F3', '#4CAF50', '#FF5722']
    train_sizes = np.linspace(0.2, 1.0, 8)

    for ax, (name, model), color in zip(axes, models_dict.items(), colors):
        train_sizes_abs, train_scores, val_scores = learning_curve(
            model, X_train, y_train,
            train_sizes=train_sizes, cv=5,
            scoring='accuracy', n_jobs=-1,
            random_state=42
        )

        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)

        ax.fill_between(train_sizes_abs, train_mean - train_std,
                         train_mean + train_std, alpha=0.15, color=color)
        ax.fill_between(train_sizes_abs, val_mean - val_std,
                         val_mean + val_std, alpha=0.15, color='#FF9800')

        ax.plot(train_sizes_abs, train_mean, 'o-', color=color,
                linewidth=2, markersize=5, label='Training Score')
        ax.plot(train_sizes_abs, val_mean, 's-', color='#FF9800',
                linewidth=2, markersize=5, label='Validation Score')

        ax.set_xlabel('Training Set Size', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title(f'Learning Curve — {name}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9, loc='lower right')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_ylim(0.4, 1.05)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('Learning Curves — Bias-Variance Diagnosis',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[INFO] Learning curves saved: {save_path}")


def save_metrics(all_metrics, save_path):
    """
    Save all evaluation metrics to a JSON file for reproducibility.

    Parameters:
        all_metrics (dict): {model_name: metrics_dict}
        save_path (str): Path to save metrics.json.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, 'w') as f:
        json.dump(all_metrics, f, indent=4)

    print(f"[INFO] Metrics saved to: {save_path}")


def run_evaluation(training_results, preprocessed_data, figures_dir, results_dir):
    """
    Execute the full evaluation pipeline.

    Pipeline:
    1. Compute metrics for all models
    2. Generate confusion matrices
    3. Plot ROC curves comparison
    4. Plot Precision-Recall curves
    5. Plot overfitting comparison
    6. Plot model comparison chart (NEW)
    7. Plot CV comparison box plots (NEW)
    8. Plot learning curves (NEW)
    9. Save metrics to JSON

    Parameters:
        training_results (dict): Output from training pipeline.
        preprocessed_data (dict): Output from preprocessing pipeline.
        figures_dir (str): Directory for saving figures.
        results_dir (str): Directory for saving metrics.json.

    Returns:
        dict: All evaluation metrics.
    """
    X_test = preprocessed_data['X_test']
    y_test = preprocessed_data['y_test']
    X_train = preprocessed_data['X_train']
    y_train = preprocessed_data['y_train']

    print("\n" + "=" * 60)
    print("STEP 3: MODEL EVALUATION")
    print("=" * 60)

    all_metrics = {}
    models_for_plots = {}

    for model_name, result in training_results.items():
        model = result['model']

        # Compute metrics
        metrics = compute_metrics(model, X_test, y_test, model_name)

        # Add cross-validation results
        metrics['cv_mean'] = result['cv_results']['cv_mean']
        metrics['cv_std'] = result['cv_results']['cv_std']
        metrics['cv_scores'] = result['cv_results']['cv_scores']
        metrics['train_score'] = result['train_score']

        # Add best params for tuned model
        if 'best_params' in result:
            metrics['best_params'] = result['best_params']

        all_metrics[model_name] = metrics
        models_for_plots[model_name] = model

        # Generate individual confusion matrix
        safe_name = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        cm_path = os.path.join(figures_dir, f'confusion_matrix_{safe_name}.png')
        plot_confusion_matrix(model, X_test, y_test, model_name, cm_path)

    # === Comparative Visualizations ===

    # ROC Curves
    plot_roc_curves(
        models_for_plots, X_test, y_test,
        os.path.join(figures_dir, 'roc_curve_comparison.png')
    )

    # Precision-Recall Curves
    plot_precision_recall_curves(
        models_for_plots, X_test, y_test,
        os.path.join(figures_dir, 'precision_recall_curve.png')
    )

    # Overfitting Analysis
    plot_overfitting_comparison(
        training_results,
        os.path.join(figures_dir, 'overfitting_comparison.png')
    )

    # === NEW Visualizations ===

    # Model Comparison Bar Chart
    plot_model_comparison(
        all_metrics,
        os.path.join(figures_dir, 'model_comparison.png')
    )

    # Cross-Validation Score Comparison
    plot_cv_comparison(
        training_results,
        os.path.join(figures_dir, 'cv_comparison.png')
    )

    # Learning Curves
    plot_learning_curves(
        models_for_plots, X_train, y_train,
        os.path.join(figures_dir, 'learning_curves.png')
    )

    # Save metrics to JSON
    save_metrics(all_metrics, os.path.join(results_dir, 'metrics.json'))

    # Print comparison summary
    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)
    print(f"{'Model':<25} {'Accuracy':<10} {'Recall':<10} {'F1':<10} {'AUC':<10}")
    print("-" * 65)
    for name, m in all_metrics.items():
        print(f"{name:<25} {m['accuracy']:<10.4f} {m['recall']:<10.4f} "
              f"{m['f1_score']:<10.4f} {m['roc_auc']:<10.4f}")

    print("\n[INFO] Evaluation pipeline complete!")
    return all_metrics
