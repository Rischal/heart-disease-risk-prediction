"""
cli.py - Command Line Interface for Heart Disease Risk Prediction

This module provides an interactive CLI that:
1. Accepts patient feature inputs from the user
2. Loads the trained best model and scaler
3. Preprocesses inputs and generates prediction
4. Outputs disease probability and risk classification

Usage:
    python -m src.cli

This interface demonstrates real-world applicability of the trained model,
allowing medical professionals to input patient data and receive immediate
risk assessments. This fulfills the Interface Development requirement
of the coursework.
"""

import os
import sys
import numpy as np
import joblib


# Feature descriptions for user-friendly prompts
FEATURE_PROMPTS = [
    {
        'name': 'age',
        'prompt': 'Age (years)',
        'type': float,
        'range': (1, 120),
        'example': '63'
    },
    {
        'name': 'sex',
        'prompt': 'Sex (1 = Male, 0 = Female)',
        'type': int,
        'range': (0, 1),
        'example': '1'
    },
    {
        'name': 'cp',
        'prompt': 'Chest Pain Type (0=Typical Angina, 1=Atypical, 2=Non-anginal, 3=Asymptomatic)',
        'type': int,
        'range': (0, 3),
        'example': '3'
    },
    {
        'name': 'trestbps',
        'prompt': 'Resting Blood Pressure (mm Hg)',
        'type': float,
        'range': (80, 250),
        'example': '145'
    },
    {
        'name': 'chol',
        'prompt': 'Serum Cholesterol (mg/dl)',
        'type': float,
        'range': (100, 600),
        'example': '233'
    },
    {
        'name': 'fbs',
        'prompt': 'Fasting Blood Sugar > 120 mg/dl (1 = True, 0 = False)',
        'type': int,
        'range': (0, 1),
        'example': '1'
    },
    {
        'name': 'restecg',
        'prompt': 'Resting ECG Results (0=Normal, 1=ST-T Abnormality, 2=LV Hypertrophy)',
        'type': int,
        'range': (0, 2),
        'example': '0'
    },
    {
        'name': 'thalach',
        'prompt': 'Maximum Heart Rate Achieved (bpm)',
        'type': float,
        'range': (60, 220),
        'example': '150'
    },
    {
        'name': 'exang',
        'prompt': 'Exercise-Induced Angina (1 = Yes, 0 = No)',
        'type': int,
        'range': (0, 1),
        'example': '0'
    },
    {
        'name': 'oldpeak',
        'prompt': 'ST Depression Induced by Exercise (relative to rest)',
        'type': float,
        'range': (0.0, 7.0),
        'example': '2.3'
    },
    {
        'name': 'slope',
        'prompt': 'Slope of Peak Exercise ST Segment (0=Upsloping, 1=Flat, 2=Downsloping)',
        'type': int,
        'range': (0, 2),
        'example': '0'
    },
    {
        'name': 'ca',
        'prompt': 'Number of Major Vessels Colored by Fluoroscopy (0-4)',
        'type': int,
        'range': (0, 4),
        'example': '0'
    },
    {
        'name': 'thal',
        'prompt': 'Thalassemia (0=Normal, 1=Fixed Defect, 2=Reversible Defect, 3=Other)',
        'type': int,
        'range': (0, 3),
        'example': '1'
    }
]


def get_project_root():
    """
    Get the project root directory.

    Returns:
        str: Absolute path to the project root.
    """
    # Navigate from src/ to the project root
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model_and_scaler(models_dir=None):
    """
    Load the trained best model and fitted scaler from disk.

    Parameters:
        models_dir (str, optional): Path to models directory.

    Returns:
        tuple: (model, scaler)
    """
    if models_dir is None:
        models_dir = os.path.join(get_project_root(), 'models')

    model_path = os.path.join(models_dir, 'best_model.joblib')
    scaler_path = os.path.join(models_dir, 'scaler.joblib')

    if not os.path.exists(model_path):
        print(f"[ERROR] Model file not found: {model_path}")
        print("[INFO] Please run 'python main.py' first to train and save the model.")
        sys.exit(1)

    if not os.path.exists(scaler_path):
        print(f"[ERROR] Scaler file not found: {scaler_path}")
        print("[INFO] Please run 'python main.py' first to train and save the scaler.")
        sys.exit(1)

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    print("[INFO] Model and scaler loaded successfully.")
    return model, scaler


def get_user_input():
    """
    Interactively collect patient feature values from the user.

    Validates each input against expected ranges and types.

    Returns:
        np.ndarray: Feature vector (1, 13) as numpy array.
    """
    print("\n" + "=" * 60)
    print("  HEART DISEASE RISK PREDICTION - Patient Data Input")
    print("=" * 60)
    print("Enter the following patient measurements:")
    print("(Type 'q' at any time to quit)\n")

    features = []

    for feat_info in FEATURE_PROMPTS:
        while True:
            try:
                user_input = input(
                    f"  {feat_info['prompt']} [e.g., {feat_info['example']}]: "
                ).strip()

                if user_input.lower() == 'q':
                    print("\n[INFO] Prediction cancelled by user.")
                    sys.exit(0)

                value = feat_info['type'](user_input)

                # Validate range
                min_val, max_val = feat_info['range']
                if value < min_val or value > max_val:
                    print(f"    [WARNING] Value {value} is outside expected range "
                          f"({min_val}-{max_val}). Proceeding anyway...")

                features.append(value)
                break

            except ValueError:
                print(f"    [ERROR] Invalid input. Please enter a valid "
                      f"{'integer' if feat_info['type'] == int else 'number'}.")

    return np.array(features).reshape(1, -1)


def predict_risk(model, scaler, features):
    """
    Generate a heart disease risk prediction.

    Parameters:
        model: Trained classifier.
        scaler: Fitted StandardScaler.
        features (np.ndarray): Raw feature vector (1, 13).

    Returns:
        dict: Prediction results.
    """
    # Scale features using the same scaler used during training
    features_scaled = scaler.transform(features)

    # Get prediction and probability
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0]

    prob_no_disease = probability[0]
    prob_disease = probability[1]

    # Risk classification based on probability thresholds
    if prob_disease >= 0.7:
        risk_level = "HIGH RISK"
        risk_color = "🔴"
        recommendation = ("Immediate medical consultation recommended. "
                          "Consider cardiac catheterization and stress testing.")
    elif prob_disease >= 0.4:
        risk_level = "MODERATE RISK"
        risk_color = "🟡"
        recommendation = ("Further diagnostic tests recommended. "
                          "Monitor lifestyle factors and schedule follow-up.")
    else:
        risk_level = "LOW RISK"
        risk_color = "🟢"
        recommendation = ("Continue healthy lifestyle. "
                          "Regular check-ups recommended.")

    return {
        'prediction': int(prediction),
        'prob_no_disease': float(prob_no_disease),
        'prob_disease': float(prob_disease),
        'risk_level': risk_level,
        'risk_color': risk_color,
        'recommendation': recommendation
    }


def display_results(results):
    """
    Display prediction results in a formatted manner.

    Parameters:
        results (dict): Output from predict_risk().
    """
    print("\n" + "=" * 60)
    print("  PREDICTION RESULTS")
    print("=" * 60)

    print(f"\n  {results['risk_color']} Risk Classification: {results['risk_level']}")
    print(f"\n  Prediction: {'Heart Disease DETECTED' if results['prediction'] == 1 else 'No Heart Disease'}")
    print(f"\n  Probabilities:")
    print(f"    - No Disease: {results['prob_no_disease']:.1%}")
    print(f"    - Disease:    {results['prob_disease']:.1%}")

    # Visual probability bar
    bar_length = 40
    filled = int(results['prob_disease'] * bar_length)
    bar = "█" * filled + "░" * (bar_length - filled)
    print(f"\n  Disease Risk: [{bar}] {results['prob_disease']:.1%}")

    print(f"\n  Recommendation: {results['recommendation']}")

    print("\n" + "-" * 60)
    print("  DISCLAIMER: This is an AI-based screening tool and should")
    print("  NOT replace professional medical diagnosis. Always consult")
    print("  a qualified healthcare provider for clinical decisions.")
    print("-" * 60)


def main():
    """
    Main CLI entry point.
    """
    print("\n" + "╔" + "═" * 58 + "╗")
    print("║  Heart Disease Risk Prediction System                    ║")
    print("║  Powered by Machine Learning (Random Forest / LR)       ║")
    print("║  STW5000CEM - Introduction to Artificial Intelligence   ║")
    print("╚" + "═" * 58 + "╝")

    # Load model and scaler
    model, scaler = load_model_and_scaler()

    while True:
        # Collect patient data
        features = get_user_input()

        # Generate prediction
        results = predict_risk(model, scaler, features)

        # Display results
        display_results(results)

        # Ask if user wants to predict another patient
        print()
        again = input("  Predict for another patient? (y/n): ").strip().lower()
        if again != 'y':
            print("\n[INFO] Thank you for using the Heart Disease Prediction System!")
            break


if __name__ == '__main__':
    main()
