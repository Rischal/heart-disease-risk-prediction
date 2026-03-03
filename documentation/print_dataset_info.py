import pandas as pd

df = pd.read_csv('data/heart.csv')

print('=' * 60)
print('  DATASET SUMMARY — UCI Cleveland Heart Disease')
print('=' * 60)
print(f'  Total Records : {len(df)}')
print(f'  Total Features: {df.shape[1] - 1} (+ 1 target)')
print(f'  Missing Values: {df.isnull().sum().sum()}')
print()
print('  Class Distribution:')
print(f'    No Disease (0): {(df["target"]==0).sum()} records ({(df["target"]==0).mean()*100:.1f}%)')
print(f'    Disease    (1): {(df["target"]==1).sum()} records ({(df["target"]==1).mean()*100:.1f}%)')
print()
print('  Feature Statistics:')
print(df.describe().round(2).to_string())
print()
print('  Feature Names:')
features = {
    'age':'Age (years)', 'sex':'Sex (1=Male, 0=Female)',
    'cp':'Chest Pain Type (0-3)', 'trestbps':'Resting Blood Pressure (mmHg)',
    'chol':'Serum Cholesterol (mg/dL)', 'fbs':'Fasting Blood Sugar >120mg/dL',
    'restecg':'Resting ECG Results (0-2)', 'thalach':'Max Heart Rate Achieved',
    'exang':'Exercise-Induced Angina', 'oldpeak':'ST Depression (exercise)',
    'slope':'Slope of Peak ST Segment', 'ca':'Major Vessels (fluoroscopy)',
    'thal':'Thalassemia Type'
}
for col, desc in features.items():
    print(f'  {col:<10}: {desc}')
print('=' * 60)
