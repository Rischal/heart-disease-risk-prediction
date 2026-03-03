import json

m = json.load(open('results/metrics.json'))

print('=' * 70)
print('  FINAL MODEL METRICS — Heart Disease Risk Prediction')
print('=' * 70)
print(f"{'Model':<25} {'Accuracy':<10} {'Precision':<11} {'Recall':<8} {'F1':<8} {'AUC':<8}")
print('-' * 70)
for k, v in m.items():
    print(f"{k:<25} {v['accuracy']:<10.4f} {v['precision']:<11.4f} {v['recall']:<8.4f} {v['f1_score']:<8.4f} {v['roc_auc']:<8.4f}")

print()
print('=== BEST HYPERPARAMETERS (Random Forest Tuned) ===')
tuned = m['Random Forest (Tuned)']
for k, v in tuned['best_params'].items():
    print(f'  {k}: {v}')

print()
print('=== CROSS-VALIDATION RESULTS ===')
for name, vals in m.items():
    print(f"  {name}: CV Mean={vals['cv_mean']:.4f}, CV Std={vals['cv_std']:.4f}")
    print(f"    Fold scores: {[round(s,4) for s in vals['cv_scores']]}")

print()
print('=== GridSearchCV Info ===')
print('  Parameter grid: n_estimators=[50,100,200], max_depth=[3,5,10,None]')
print('                  min_samples_split=[2,5,10], min_samples_leaf=[1,2,4]')
print('  Total combinations: 3 x 4 x 3 x 3 = 108')
print('  CV folds: 5')
print('  Total model fits: 108 x 5 = 540')
print('=' * 70)
