import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, HalvingGridSearchCV
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Load file
df_cleaned = pd.read_csv('cleaned_data.csv')

# Separate Features (X) and Target (y)
X = df_cleaned.drop('target', axis=1)
y = df_cleaned['target']

# Use stratify to ensure category balance in training/testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

param_grid = {
    'n_estimators': [100, 300, 500],
    'max_depth': [3, 6, 10],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.8, 1.0]
}

# Initialize XGBoost - verbosity added for tree-level logging
xgb = XGBClassifier(
    tree_method='hist', 
    objective='multi:softprob', 
    random_state=42, 
    n_jobs=-1,
    verbosity=2 
)

halving_search = HalvingGridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    cv=StratifiedKFold(n_splits=3),
    scoring='accuracy',
    verbose=3,
    n_jobs=-1,
    factor=3,            
    resource='n_samples', 
    aggressive_elimination=False
)

# Fit the tuner
halving_search.fit(X_train, y_train)

# Use the best model found
model = halving_search.best_estimator_

print("-" * 30)
print(f"Best Parameters: {halving_search.best_params_}")
print(f"Best CV Score: {halving_search.best_score_*100:.2f}%")
print("-" * 30)

# Evaluation
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\TEST ACCURACY: {acc*100:.2f}%")

# Reconstruct target names for report
target_ids = sorted(df_cleaned['target'].unique())
target_names = [str(i) for i in target_ids] 

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=target_names))

# Confusion Matrix
plt.figure(figsize=(12,8))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', xticklabels=target_names, yticklabels=target_names, cmap='Blues')
plt.title('Hyperparameter Tuned Model Accuracy')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# Export best model
joblib.dump(model, 'wgu_bookkeeping_model.pkl')
