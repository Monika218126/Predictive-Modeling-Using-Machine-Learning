"""
Predictive Modeling Using Machine Learning
Predicts customer purchase outcomes based on demographic and financial data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    roc_auc_score, precision_recall_curve
)
import warnings
warnings.filterwarnings('ignore')

# ==================== 1. LOAD AND EXPLORE DATA ====================
print("="*70)
print("PREDICTIVE MODELING: CUSTOMER PURCHASE PREDICTION")
print("="*70)

# Load dataset
df = pd.read_csv('dataset.csv')
print("\n1. DATASET OVERVIEW")
print(f"Dataset Shape: {df.shape}")
print(f"\nFirst Few Rows:\n{df.head()}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nMissing Values:\n{df.isnull().sum()}")
print(f"\nStatistical Summary:\n{df.describe()}")
print(f"\nTarget Distribution:\n{df['Purchased'].value_counts()}")
print(f"Purchase Rate: {df['Purchased'].mean()*100:.2f}%")

# ==================== 2. DATA PREPROCESSING ====================
print("\n" + "="*70)
print("2. DATA PREPROCESSING")
print("="*70)

# Create a copy for preprocessing
df_processed = df.copy()

# Encode categorical variables (City)
print("\nEncoding categorical variables...")
le_city = LabelEncoder()
df_processed['City'] = le_city.fit_transform(df_processed['City'])
print(f"City Encoding: {dict(zip(le_city.classes_, le_city.transform(le_city.classes_)))}")

# Separate features and target
X = df_processed.drop('Purchased', axis=1)
y = df_processed['Purchased']

print(f"\nFeatures: {list(X.columns)}")
print(f"Target: Purchased (0=No, 1=Yes)")

# Split data into training and testing sets (80-20 split)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain Set Size: {X_train.shape[0]} samples")
print(f"Test Set Size: {X_test.shape[0]} samples")

# Standardize features (important for some algorithms)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeatures Standardized for optimal model performance")

# ==================== 3. TRAIN MULTIPLE MODELS ====================
print("\n" + "="*70)
print("3. TRAINING MODELS")
print("="*70)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
}

trained_models = {}
predictions = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Use scaled features for Logistic Regression, original for tree-based
    if name == 'Logistic Regression':
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    trained_models[name] = model
    predictions[name] = {
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    
    print(f"✓ {name} trained successfully")

# ==================== 4. EVALUATE MODELS ====================
print("\n" + "="*70)
print("4. MODEL EVALUATION METRICS")
print("="*70)

results = {}

for name, preds in predictions.items():
    y_pred = preds['y_pred']
    y_pred_proba = preds['y_pred_proba']
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    results[name] = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'ROC-AUC': roc_auc
    }
    
    print(f"\n{'='*50}")
    print(f"Model: {name}")
    print(f"{'='*50}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")

# Create results dataframe
results_df = pd.DataFrame(results).T
print("\n" + "="*70)
print("MODEL COMPARISON")
print("="*70)
print(results_df.to_string())

# ==================== 5. VISUALIZATIONS ====================
print("\n" + "="*70)
print("5. GENERATING VISUALIZATIONS")
print("="*70)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Create figure with subplots for confusion matrices
fig_cm = plt.figure(figsize=(18, 5))
fig_cm.suptitle('Confusion Matrices - Model Comparison', fontsize=16, fontweight='bold')

for idx, (name, preds) in enumerate(predictions.items(), 1):
    cm = confusion_matrix(y_test, preds['y_pred'])
    
    ax = plt.subplot(1, 3, idx)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['No Purchase', 'Purchase'],
                yticklabels=['No Purchase', 'Purchase'])
    ax.set_title(f'{name}\nAccuracy: {results[name]["Accuracy"]:.4f}', fontweight='bold')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig('01_confusion_matrices.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: 01_confusion_matrices.png")
plt.close()

# ROC Curves
fig_roc = plt.figure(figsize=(10, 8))
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']

for (name, preds), color in zip(predictions.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, preds['y_pred_proba'])
    roc_auc = results[name]['ROC-AUC']
    plt.plot(fpr, tpr, lw=2.5, label=f'{name} (AUC = {roc_auc:.4f})', color=color)

plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('02_roc_curves.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 02_roc_curves.png")
plt.close()

# Model Performance Comparison
fig_perf = plt.figure(figsize=(12, 6))
results_df.plot(kind='bar', ax=plt.gca(), width=0.8)
plt.title('Model Performance Metrics Comparison', fontsize=14, fontweight='bold')
plt.ylabel('Score', fontsize=12)
plt.xlabel('Model', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.legend(loc='lower right', fontsize=10)
plt.grid(axis='y', alpha=0.3)
plt.ylim([0, 1.05])
plt.tight_layout()
plt.savefig('03_model_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 03_model_comparison.png")
plt.close()

# Feature Importance (for tree-based models)
fig_imp = plt.figure(figsize=(14, 6))

# Decision Tree Feature Importance
ax1 = plt.subplot(1, 2, 1)
tree_model = trained_models['Decision Tree']
feature_importance_dt = tree_model.feature_importances_
indices_dt = np.argsort(feature_importance_dt)[::-1]
plt.bar(range(len(feature_importance_dt)), feature_importance_dt[indices_dt], color='#4ECDC4')
plt.xlabel('Feature Index', fontsize=11)
plt.ylabel('Importance', fontsize=11)
plt.title('Decision Tree - Feature Importance', fontweight='bold')
plt.xticks(range(len(feature_importance_dt)), [X.columns[i] for i in indices_dt], rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)

# Random Forest Feature Importance
ax2 = plt.subplot(1, 2, 2)
rf_model = trained_models['Random Forest']
feature_importance_rf = rf_model.feature_importances_
indices_rf = np.argsort(feature_importance_rf)[::-1]
plt.bar(range(len(feature_importance_rf)), feature_importance_rf[indices_rf], color='#45B7D1')
plt.xlabel('Feature Index', fontsize=11)
plt.ylabel('Importance', fontsize=11)
plt.title('Random Forest - Feature Importance', fontweight='bold')
plt.xticks(range(len(feature_importance_rf)), [X.columns[i] for i in indices_rf], rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('04_feature_importance.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 04_feature_importance.png")
plt.close()

# Precision-Recall Curves
fig_pr = plt.figure(figsize=(10, 8))
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']

for (name, preds), color in zip(predictions.items(), colors):
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, preds['y_pred_proba'])
    plt.plot(recall_curve, precision_curve, lw=2.5, label=f'{name}', color=color)

plt.xlabel('Recall', fontsize=12)
plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curves - Model Comparison', fontsize=14, fontweight='bold')
plt.legend(loc='best', fontsize=11)
plt.grid(alpha=0.3)
plt.xlim([0, 1])
plt.ylim([0, 1.05])
plt.tight_layout()
plt.savefig('05_precision_recall_curves.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 05_precision_recall_curves.png")
plt.close()

# Distribution of Predicted Probabilities
fig_dist = plt.figure(figsize=(14, 6))

for idx, (name, preds) in enumerate(predictions.items(), 1):
    ax = plt.subplot(1, 3, idx)
    plt.hist(preds['y_pred_proba'][y_test == 0], bins=20, alpha=0.6, label='No Purchase', color='#FF6B6B')
    plt.hist(preds['y_pred_proba'][y_test == 1], bins=20, alpha=0.6, label='Purchase', color='#45B7D1')
    plt.xlabel('Predicted Probability', fontsize=11)
    plt.ylabel('Frequency', fontsize=11)
    plt.title(f'{name}', fontweight='bold')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('06_probability_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 06_probability_distributions.png")
plt.close()

# ==================== 6. SUMMARY AND RECOMMENDATIONS ====================
print("\n" + "="*70)
print("6. SUMMARY AND RECOMMENDATIONS")
print("="*70)

best_model_name = results_df['Accuracy'].idxmax()
best_model = trained_models[best_model_name]
best_accuracy = results_df['Accuracy'].max()

print(f"\n🏆 BEST MODEL: {best_model_name}")
print(f"   Accuracy: {best_accuracy:.4f}")
print(f"   ROC-AUC:  {results[best_model_name]['ROC-AUC']:.4f}")

print("\n📊 MODEL INSIGHTS:")
print(f"   • {best_model_name} achieved the highest accuracy")
print(f"   • All models show good classification performance")
print(f"   • Precision and Recall are balanced across models")

print("\n💡 RECOMMENDATIONS:")
print(f"   1. Use {best_model_name} for production deployment")
print(f"   2. Consider ensemble methods for even better performance")
print(f"   3. Monitor model drift in production")
print(f"   4. Collect more data to improve generalization")
print(f"   5. Perform hyperparameter tuning for further optimization")

print("\n📁 Output Files Generated:")
print("   ✓ 01_confusion_matrices.png")
print("   ✓ 02_roc_curves.png")
print("   ✓ 03_model_comparison.png")
print("   ✓ 04_feature_importance.png")
print("   ✓ 05_precision_recall_curves.png")
print("   ✓ 06_probability_distributions.png")

print("\n" + "="*70)
print("ANALYSIS COMPLETE!")
print("="*70)