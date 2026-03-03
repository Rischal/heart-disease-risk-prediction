"""
models.py - Model Definitions and Hyperparameter Tuning

This module defines the AI models used for heart disease prediction:
1. Logistic Regression (baseline linear model)
2. Random Forest (ensemble non-linear model)
3. Random Forest with GridSearchCV (optimized ensemble model)

Academic Discussion - Algorithm Selection Justification:

WHY LOGISTIC REGRESSION?
- Logistic Regression is a LINEAR classifier that models the probability of
  heart disease as a sigmoid function of a linear combination of features:
      P(disease) = 1 / (1 + exp(-(w0 + w1*age + w2*chol + ... + wn*thal)))
- It assumes a LINEAR DECISION BOUNDARY in feature space, meaning it can
  only separate classes with a straight line (or hyperplane in higher dimensions).
- Strengths: interpretable coefficients, fast training, works well when features
  have approximately linear relationships with the log-odds of the outcome.
- Limitation: cannot capture non-linear interactions between features (e.g., the
  combined effect of age AND high cholesterol may be greater than their individual effects).

WHY RANDOM FOREST?
- Random Forest is an ENSEMBLE of decision trees that handles NON-LINEARITY naturally.
- Each tree learns different patterns through:
  1. Bootstrap sampling (random subsets of training data)
  2. Random feature selection at each split
- It captures complex feature interactions (e.g., high age + high cholesterol + low
  max heart rate → very high risk) that Logistic Regression misses.
- The ensemble averaging reduces VARIANCE (overfitting) while maintaining low BIAS.
- Random Forest provides FEATURE IMPORTANCE scores, which are valuable for
  medical interpretability.

BIAS-VARIANCE TRADEOFF:
- Logistic Regression has HIGH BIAS (underfitting risk) but LOW VARIANCE.
- A single Decision Tree has LOW BIAS but HIGH VARIANCE (overfitting risk).
- Random Forest reduces variance via ensemble averaging while keeping bias low.
- GridSearchCV further optimizes this tradeoff by finding the best hyperparameters.

COMPARATIVE ANALYSIS RATIONALE:
Comparing a linear model (LR) with a non-linear ensemble (RF) reveals whether
heart disease prediction benefits from capturing feature interactions. Medical
literature suggests complex interactions exist (e.g., age-cholesterol-exercise
interplay), so we expect Random Forest to outperform Logistic Regression.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV


def build_logistic_regression():
    """
    Build a Logistic Regression model for binary classification.

    Configuration:
    - max_iter=1000: Ensures convergence for scaled medical data.
    - random_state=42: Reproducibility across runs.
    - solver='lbfgs': Default solver, efficient for small datasets.

    Academic Note:
    Logistic Regression models the log-odds of heart disease as a linear
    function of input features. The sigmoid function maps this to a
    probability between 0 and 1. A threshold of 0.5 is used by default,
    but in medical contexts, lowering this threshold can increase recall
    (sensitivity) at the cost of precision.

    Returns:
        LogisticRegression: Configured model instance.
    """
    model = LogisticRegression(
        max_iter=1000,        # Sufficient iterations for convergence
        random_state=42,      # Reproducibility
        solver='lbfgs',       # Good for small datasets
        class_weight=None     # No class weighting (balanced dataset)
    )
    print("[INFO] Logistic Regression model created (linear classifier)")
    return model


def build_random_forest():
    """
    Build a default Random Forest model for binary classification.

    Configuration:
    - n_estimators=100: Standard number of trees in the ensemble.
    - random_state=42: Reproducibility across runs.

    Academic Note:
    Random Forest builds multiple decision trees on bootstrapped samples
    and averages their predictions (majority vote for classification).
    This "wisdom of the crowd" approach reduces overfitting compared
    to a single decision tree. Each tree sees a random subset of features
    at each split, ensuring diversity among trees.

    Returns:
        RandomForestClassifier: Configured model instance.
    """
    model = RandomForestClassifier(
        n_estimators=100,     # Number of trees in the forest
        random_state=42,      # Reproducibility
        n_jobs=-1             # Use all CPU cores for parallel training
    )
    print("[INFO] Random Forest model created (100 trees, default hyperparameters)")
    return model


def build_tuned_random_forest(X_train, y_train, cv=5):
    """
    Build a Random Forest with GridSearchCV hyperparameter tuning.

    This performs an exhaustive search over the specified parameter grid
    using 5-fold cross-validation to find the optimal configuration.

    Hyperparameters Tuned:
    - n_estimators: Number of trees. More trees reduce variance but
      increase computation. Diminishing returns beyond a certain point.
    - max_depth: Maximum tree depth. Controls model complexity.
      Shallow trees → underfitting; deep trees → overfitting.
    - min_samples_split: Minimum samples required to split a node.
      Higher values prevent splitting on small, noisy subsets.
    - min_samples_leaf: Minimum samples per leaf. Acts as a smoothing
      parameter; higher values create more general predictions.

    Academic Note on GridSearchCV:
    GridSearchCV evaluates every combination of hyperparameters using
    cross-validation. For each combination, it trains the model on k-1
    folds and validates on the held-out fold, repeating k times. The
    combination with the highest average validation score is selected.
    This is computationally expensive but provides a reliable estimate
    of generalization performance.

    Parameters:
        X_train (np.ndarray): Scaled training features.
        y_train (pd.Series): Training labels.
        cv (int): Number of cross-validation folds.

    Returns:
        tuple: (best_model, best_params, cv_results)
    """
    # Define the parameter grid for exhaustive search
    param_grid = {
        'n_estimators': [50, 100, 200],       # Number of trees
        'max_depth': [5, 10, 15, None],        # None = unlimited depth
        'min_samples_split': [2, 5, 10],       # Min samples to split
        'min_samples_leaf': [1, 2, 4]          # Min samples per leaf
    }

    # Total combinations = 3 × 4 × 3 × 3 = 108 × 5 folds = 540 fits
    print("[INFO] Starting GridSearchCV for Random Forest...")
    print(f"[INFO] Parameter grid: {param_grid}")
    print(f"[INFO] Total combinations to evaluate: "
          f"{3 * 4 * 3 * 3} × {cv} folds = {3 * 4 * 3 * 3 * cv} fits")

    base_rf = RandomForestClassifier(random_state=42, n_jobs=-1)

    grid_search = GridSearchCV(
        estimator=base_rf,
        param_grid=param_grid,
        cv=cv,                    # 5-fold cross-validation
        scoring='accuracy',       # Optimize for accuracy
        n_jobs=-1,                # Parallel computation
        verbose=1,                # Show progress
        return_train_score=True   # Track train scores for overfitting analysis
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_

    print(f"\n[INFO] GridSearchCV complete!")
    print(f"[INFO] Best parameters: {best_params}")
    print(f"[INFO] Best cross-validation accuracy: {best_score:.4f}")

    return best_model, best_params, grid_search
