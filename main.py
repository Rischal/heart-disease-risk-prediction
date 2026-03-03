"""
main.py - Full Pipeline Orchestration

This is the main entry point for the Heart Disease Risk Prediction project.
Running this script executes the complete ML pipeline:

1. Data Preprocessing (loading, cleaning, scaling, splitting)
2. Model Training (LR, RF, Tuned RF with GridSearchCV)
3. Model Evaluation (metrics, visualizations, comparisons)
4. Explainability Analysis (feature importance, false negatives)

Usage:
    python main.py

All outputs (models, figures, metrics) are saved to their respective directories.
The pipeline is designed for reproducibility — running it again with the same data
and random seeds produces identical results.

Project: Comparative and Explainable Heart Disease Risk Prediction
         Using Logistic Regression and Random Forest
Module:  STW5000CEM - Introduction to Artificial Intelligence
"""

import os
import sys
import time


def get_project_root():
    """Get the absolute path to the project root directory."""
    return os.path.dirname(os.path.abspath(__file__))


def main():
    """
    Execute the full heart disease prediction pipeline.

    Pipeline Steps:
    1. Preprocessing: Load data → Handle missing values → Scale features → Split
    2. Training: Logistic Regression → Random Forest → Tuned Random Forest
    3. Evaluation: Compute metrics → Generate visualizations → Save results
    4. Explainability: Feature importance → False negative analysis
    """
    start_time = time.time()

    # === Setup Paths ===
    project_root = get_project_root()
    data_path = os.path.join(project_root, 'data', 'heart.csv')
    models_dir = os.path.join(project_root, 'models')
    results_dir = os.path.join(project_root, 'results')
    figures_dir = os.path.join(results_dir, 'figures')

    # Create output directories
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    print("=" * 60)
    print("  Heart Disease Risk Prediction - Full Pipeline")
    print("  Logistic Regression vs Random Forest (Comparative)")
    print("  STW5000CEM - Introduction to Artificial Intelligence")
    print("=" * 60)
    print(f"\nProject root: {project_root}")
    print(f"Data path:    {data_path}")
    print(f"Models dir:   {models_dir}")
    print(f"Results dir:  {results_dir}")

    # === STEP 1: Preprocessing ===
    from src.preprocessing import run_preprocessing

    preprocessed_data = run_preprocessing(
        data_path=data_path,
        save_dir=models_dir,
        figures_dir=figures_dir
    )

    # === STEP 1.5: EDA Visualizations ===
    from src.eda_visualizations import run_eda_visualizations

    eda_results = run_eda_visualizations(
        df=preprocessed_data['df'],
        figures_dir=figures_dir
    )

    # === STEP 2: Training ===
    from src.train import run_training_pipeline

    training_results = run_training_pipeline(
        preprocessed_data=preprocessed_data,
        models_dir=models_dir,
        figures_dir=figures_dir
    )

    # === STEP 3: Evaluation ===
    from src.evaluate import run_evaluation

    evaluation_results = run_evaluation(
        training_results=training_results,
        preprocessed_data=preprocessed_data,
        figures_dir=figures_dir,
        results_dir=results_dir
    )

    # === STEP 4: Explainability ===
    from src.explainability import run_explainability

    explainability_results = run_explainability(
        training_results=training_results,
        preprocessed_data=preprocessed_data,
        figures_dir=figures_dir
    )

    # === Pipeline Summary ===
    elapsed = time.time() - start_time

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"\n  Time elapsed: {elapsed:.1f} seconds")
    print(f"\n  Outputs generated:")
    print(f"    Models:  {models_dir}/")

    # List saved files
    for subdir in [models_dir, figures_dir, results_dir]:
        if os.path.exists(subdir):
            files = [f for f in os.listdir(subdir)
                     if os.path.isfile(os.path.join(subdir, f))]
            if files:
                rel_dir = os.path.relpath(subdir, project_root)
                for f in sorted(files):
                    print(f"      - {rel_dir}/{f}")

    print(f"\n  Next steps:")
    print(f"    1. Review figures in: {os.path.relpath(figures_dir, project_root)}/")
    print(f"    2. Check metrics in:  {os.path.relpath(results_dir, project_root)}/metrics.json")
    print(f"    3. Run CLI:           python -m src.cli")

    print("\n" + "=" * 60)
    print("Thank you for using Heart Disease Risk Prediction System!")
    print("=" * 60)


if __name__ == '__main__':
    main()
