"""
eda_visualizations.py - Exploratory Data Analysis Visualizations

This module generates publication-quality EDA plots for the Heart Disease dataset:
1. Target class distribution (bar chart)
2. Feature distributions by target class (histogram grid)
3. Box plots for continuous features by target class
4. Age distribution analysis with KDE
5. Gender vs Heart Disease analysis

Academic Note:
EDA is the essential first step in any data science pipeline. It reveals:
- Class balance (critical for choosing evaluation metrics)
- Feature distributions (guides preprocessing decisions)
- Potential outliers (informs data cleaning)
- Feature-target relationships (guides feature engineering)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def plot_target_distribution(df, save_path):
    """
    Plot the distribution of the target variable (Heart Disease vs No Disease).

    Academic Note:
    Understanding class balance is critical because:
    - Imbalanced datasets can bias models toward the majority class
    - Evaluation metrics (accuracy vs F1 vs AUC) must be chosen accordingly
    - The UCI Heart Disease dataset is approximately balanced (~55% disease)

    Parameters:
        df (pd.DataFrame): Dataset with 'target' column.
        save_path (str): Path to save the figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))

    counts = df['target'].value_counts().sort_index()
    labels = ['No Disease (0)', 'Disease (1)']
    colors = ['#3498db', '#e74c3c']

    bars = ax.bar(labels, counts.values, color=colors, edgecolor='white',
                  linewidth=2, width=0.6, alpha=0.9)

    # Add count and percentage labels
    total = len(df)
    for bar, count in zip(bars, counts.values):
        pct = count / total * 100
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 2,
                f'{count}\n({pct:.1f}%)', ha='center', va='bottom',
                fontsize=12, fontweight='bold')

    ax.set_xlabel('Heart Disease Status', fontsize=13)
    ax.set_ylabel('Number of Patients', fontsize=13)
    ax.set_title('Target Variable Distribution — Heart Disease Dataset',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_ylim(0, max(counts.values) * 1.2)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[INFO] Target distribution plot saved: {save_path}")


def plot_feature_distributions(df, save_path):
    """
    Plot histograms for all 13 features, colored by target class.

    Academic Note:
    Overlapping distributions indicate features with limited discriminative
    power, while well-separated distributions suggest strong predictors.
    Features like 'cp' (chest pain type) and 'thalach' (max heart rate)
    typically show good separation between disease and no-disease groups.

    Parameters:
        df (pd.DataFrame): Full dataset.
        save_path (str): Path to save the figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    features = [c for c in df.columns if c != 'target']
    n_features = len(features)
    ncols = 4
    nrows = (n_features + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(20, nrows * 4))
    axes = axes.flatten()

    feature_labels = {
        'age': 'Age', 'sex': 'Sex', 'cp': 'Chest Pain Type',
        'trestbps': 'Resting BP', 'chol': 'Cholesterol',
        'fbs': 'Fasting Blood Sugar', 'restecg': 'Resting ECG',
        'thalach': 'Max Heart Rate', 'exang': 'Exercise Angina',
        'oldpeak': 'ST Depression', 'slope': 'ST Slope',
        'ca': 'Major Vessels', 'thal': 'Thalassemia'
    }

    for i, feat in enumerate(features):
        ax = axes[i]
        df_no = df[df['target'] == 0][feat]
        df_yes = df[df['target'] == 1][feat]

        ax.hist(df_no, bins=20, alpha=0.6, color='#3498db', label='No Disease',
                edgecolor='white', linewidth=0.5)
        ax.hist(df_yes, bins=20, alpha=0.6, color='#e74c3c', label='Disease',
                edgecolor='white', linewidth=0.5)

        ax.set_title(feature_labels.get(feat, feat), fontsize=11, fontweight='bold')
        ax.set_xlabel(feat, fontsize=9)
        ax.set_ylabel('Count', fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.2)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Remove unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle('Feature Distributions by Heart Disease Status',
                 fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[INFO] Feature distributions saved: {save_path}")


def plot_box_plots(df, save_path):
    """
    Plot box plots for key continuous features grouped by target class.

    Academic Note:
    Box plots reveal:
    - Median differences between groups (central tendency)
    - Spread of values (IQR indicates variability)
    - Outliers (points beyond whiskers)
    - Whether features have significantly different distributions for
      disease vs. no-disease patients

    Parameters:
        df (pd.DataFrame): Full dataset.
        save_path (str): Path to save the figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    continuous_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    feature_labels = {
        'age': 'Age (years)', 'trestbps': 'Resting Blood\nPressure (mm Hg)',
        'chol': 'Serum Cholesterol\n(mg/dl)', 'thalach': 'Max Heart Rate\nAchieved',
        'oldpeak': 'ST Depression\n(Exercise vs Rest)'
    }

    fig, axes = plt.subplots(1, len(continuous_features), figsize=(22, 6))

    colors = ['#3498db', '#e74c3c']

    for i, feat in enumerate(continuous_features):
        ax = axes[i]
        # Create grouped boxplot data manually
        data_no = df[df['target'] == 0][feat]
        data_yes = df[df['target'] == 1][feat]
        bp = ax.boxplot([data_no, data_yes], labels=['No Disease', 'Disease'],
                        patch_artist=True, widths=0.5,
                        medianprops=dict(color='black', linewidth=2),
                        whiskerprops=dict(linewidth=1.5),
                        capprops=dict(linewidth=1.5))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_xlabel('')
        ax.set_ylabel(feature_labels.get(feat, feat), fontsize=11)
        ax.set_title(feat.upper(), fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('Continuous Feature Distributions by Heart Disease Status',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[INFO] Box plots saved: {save_path}")


def plot_age_distribution(df, save_path):
    """
    Plot age distribution with KDE overlay, colored by heart disease status.

    Academic Note:
    Age is a well-established risk factor for cardiovascular disease.
    The American Heart Association identifies age > 55 (men) and > 65 (women)
    as significant risk factors. This visualization tests whether our dataset
    reflects this known medical relationship.

    Parameters:
        df (pd.DataFrame): Full dataset.
        save_path (str): Path to save the figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    df_no = df[df['target'] == 0]['age']
    df_yes = df[df['target'] == 1]['age']

    ax.hist(df_no, bins=20, alpha=0.5, color='#3498db', label='No Disease',
            edgecolor='white', density=True)
    ax.hist(df_yes, bins=20, alpha=0.5, color='#e74c3c', label='Disease',
            edgecolor='white', density=True)

    # KDE overlays
    from scipy.stats import gaussian_kde
    kde_no = gaussian_kde(df_no)
    kde_yes = gaussian_kde(df_yes)
    x_range = np.linspace(df['age'].min() - 5, df['age'].max() + 5, 200)
    ax.plot(x_range, kde_no(x_range), color='#2980b9', linewidth=2.5, linestyle='-')
    ax.plot(x_range, kde_yes(x_range), color='#c0392b', linewidth=2.5, linestyle='-')

    ax.set_xlabel('Age (years)', fontsize=13)
    ax.set_ylabel('Density', fontsize=13)
    ax.set_title('Age Distribution by Heart Disease Status', fontsize=14, fontweight='bold')
    ax.legend(fontsize=12, framealpha=0.9)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Add mean lines
    ax.axvline(df_no.mean(), color='#2980b9', linestyle='--', linewidth=1.5, alpha=0.7,
               label=f'No Disease Mean: {df_no.mean():.1f}')
    ax.axvline(df_yes.mean(), color='#c0392b', linestyle='--', linewidth=1.5, alpha=0.7,
               label=f'Disease Mean: {df_yes.mean():.1f}')
    ax.legend(fontsize=10, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[INFO] Age distribution saved: {save_path}")


def plot_gender_analysis(df, save_path):
    """
    Plot heart disease prevalence by gender.

    Academic Note:
    Men have a statistically higher risk of heart disease compared to
    pre-menopausal women, partly due to the protective effects of estrogen.
    Post-menopause, women's risk approaches that of men. This visualization
    verifies whether the dataset reflects known epidemiological patterns.

    Parameters:
        df (pd.DataFrame): Full dataset.
        save_path (str): Path to save the figure.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Grouped bar chart
    gender_target = df.groupby(['sex', 'target']).size().unstack(fill_value=0)
    gender_labels = ['Female', 'Male']
    x = np.arange(len(gender_labels))
    width = 0.3

    bars1 = ax1.bar(x - width / 2, gender_target[0], width,
                    label='No Disease', color='#3498db', edgecolor='white', linewidth=1.5)
    bars2 = ax1.bar(x + width / 2, gender_target[1], width,
                    label='Disease', color='#e74c3c', edgecolor='white', linewidth=1.5)

    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 1,
                 str(int(bar.get_height())), ha='center', va='bottom', fontsize=11, fontweight='bold')
    for bar in bars2:
        ax1.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 1,
                 str(int(bar.get_height())), ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax1.set_xticks(x)
    ax1.set_xticklabels(gender_labels, fontsize=12)
    ax1.set_ylabel('Count', fontsize=12)
    ax1.set_title('Heart Disease by Gender (Count)', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # Right: Percentage stacked bar
    gender_pct = gender_target.div(gender_target.sum(axis=1), axis=0) * 100
    ax2.barh(gender_labels, gender_pct[0], color='#3498db', label='No Disease',
             edgecolor='white', linewidth=1.5, height=0.5)
    ax2.barh(gender_labels, gender_pct[1], left=gender_pct[0], color='#e74c3c',
             label='Disease', edgecolor='white', linewidth=1.5, height=0.5)

    # Add percentage labels
    for i, (no_d, d) in enumerate(zip(gender_pct[0], gender_pct[1])):
        ax2.text(no_d / 2, i, f'{no_d:.1f}%', ha='center', va='center',
                 fontsize=11, fontweight='bold', color='white')
        ax2.text(no_d + d / 2, i, f'{d:.1f}%', ha='center', va='center',
                 fontsize=11, fontweight='bold', color='white')

    ax2.set_xlabel('Percentage (%)', fontsize=12)
    ax2.set_title('Heart Disease by Gender (Proportional)', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11, loc='lower right')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    fig.suptitle('Gender Analysis — Heart Disease Prevalence',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[INFO] Gender analysis saved: {save_path}")


def run_eda_visualizations(df, figures_dir):
    """
    Execute all EDA visualizations.

    Parameters:
        df (pd.DataFrame): Full dataset (before train-test split).
        figures_dir (str): Directory to save figures.

    Returns:
        dict: Summary of EDA findings.
    """
    print("\n" + "=" * 60)
    print("EDA: EXPLORATORY DATA ANALYSIS VISUALIZATIONS")
    print("=" * 60)

    os.makedirs(figures_dir, exist_ok=True)

    # 1. Target Distribution
    print("\n--- Target Variable Distribution ---")
    plot_target_distribution(df, os.path.join(figures_dir, 'target_distribution.png'))

    # 2. Feature Distributions
    print("\n--- Feature Distributions by Target ---")
    plot_feature_distributions(df, os.path.join(figures_dir, 'feature_distributions.png'))

    # 3. Box Plots
    print("\n--- Box Plots for Continuous Features ---")
    plot_box_plots(df, os.path.join(figures_dir, 'box_plots_by_target.png'))

    # 4. Age Distribution
    print("\n--- Age Distribution Analysis ---")
    plot_age_distribution(df, os.path.join(figures_dir, 'age_distribution.png'))

    # 5. Gender Analysis
    print("\n--- Gender vs Heart Disease ---")
    plot_gender_analysis(df, os.path.join(figures_dir, 'gender_analysis.png'))

    print("\n[INFO] All EDA visualizations complete!")

    return {
        'total_samples': len(df),
        'disease_count': int(df['target'].sum()),
        'no_disease_count': int((df['target'] == 0).sum()),
        'class_ratio': float(df['target'].mean())
    }
