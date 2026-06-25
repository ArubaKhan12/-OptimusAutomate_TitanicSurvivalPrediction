"""
TASK 1: Titanic Survival Prediction
OptimusAutomate Internship - Machine Learning Task
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# COLOUR PALETTE
# ─────────────────────────────────────────────
DARK   = "#1a1a2e"
MID    = "#16213e"
ACCENT = "#0f3460"
GOLD   = "#e94560"
TEAL   = "#00b4d8"
LIGHT  = "#f0f0f0"
GREEN  = "#06d6a0"
ORANGE = "#ff9f1c"

plt.rcParams.update({
    'figure.facecolor': DARK,
    'axes.facecolor':   MID,
    'axes.edgecolor':   LIGHT,
    'axes.labelcolor':  LIGHT,
    'xtick.color':      LIGHT,
    'ytick.color':      LIGHT,
    'text.color':       LIGHT,
    'grid.color':       ACCENT,
    'grid.alpha':       0.4,
})

# ─────────────────────────────────────────────
# 1. GENERATE REALISTIC TITANIC-LIKE DATASET
# ─────────────────────────────────────────────
np.random.seed(42)
n = 891

pclass   = np.random.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])
sex      = np.random.choice(['male', 'female'], n, p=[0.65, 0.35])
age_raw  = np.where(np.random.rand(n) < 0.20, np.nan,
                    np.clip(np.random.normal(30, 14, n), 0.5, 80))
sibsp    = np.random.choice([0,1,2,3,4,5], n, p=[0.68,0.23,0.06,0.02,0.005,0.005])
parch    = np.random.choice([0,1,2,3,4],   n, p=[0.76,0.13,0.09,0.01,0.01])
fare_raw = np.clip(np.random.exponential(32, n), 3, 512)
embarked = np.random.choice(['S','C','Q'], n, p=[0.72,0.19,0.09])
cabin    = np.where(np.random.rand(n) < 0.77, None, 'Known')

# Survival probabilities (realistic biases)
surv_prob = np.full(n, 0.35)
surv_prob[sex == 'female']  += 0.40
surv_prob[pclass == 1]      += 0.20
surv_prob[pclass == 2]      += 0.08
surv_prob[pclass == 3]      -= 0.10
surv_prob[np.where(~np.isnan(age_raw), age_raw, 30) < 15] += 0.15
surv_prob = np.clip(surv_prob, 0, 1)
survived = (np.random.rand(n) < surv_prob).astype(int)

df = pd.DataFrame({
    'PassengerId': range(1, n+1),
    'Survived':   survived,
    'Pclass':     pclass,
    'Sex':        sex,
    'Age':        age_raw,
    'SibSp':      sibsp,
    'Parch':      parch,
    'Fare':       fare_raw,
    'Embarked':   embarked,
    'Cabin':      cabin,
})

print("=" * 60)
print("  TITANIC SURVIVAL PREDICTION  |  OptimusAutomate")
print("=" * 60)
print(f"\nDataset shape : {df.shape}")
print(f"Survival rate : {df['Survived'].mean()*100:.1f}%")
print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum()>0]}")

# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
df['Age'].fillna(df.groupby(['Pclass','Sex'])['Age'].transform('median'), inplace=True)
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna('S', inplace=True)
df['Fare'].fillna(df['Fare'].median(), inplace=True)
df['HasCabin']      = df['Cabin'].notna().astype(int)
df['FamilySize']    = df['SibSp'] + df['Parch'] + 1
df['IsAlone']       = (df['FamilySize'] == 1).astype(int)
df['Sex_encoded']   = (df['Sex'] == 'female').astype(int)
df['AgeBin']        = pd.cut(df['Age'], bins=[0,12,18,35,60,80],
                              labels=['Child','Teen','Adult','MidAge','Senior'])
df['FareBin']       = pd.qcut(df['Fare'], q=4, labels=['Low','Med','High','VHigh'])
le = LabelEncoder()
for col in ['Embarked', 'AgeBin', 'FareBin']:
    df[col+'_enc'] = le.fit_transform(df[col].astype(str))

features = ['Pclass','Sex_encoded','Age','SibSp','Parch','Fare',
            'Embarked_enc','HasCabin','FamilySize','IsAlone',
            'AgeBin_enc','FareBin_enc']

X = df[features].fillna(df[features].median())
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler   = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ─────────────────────────────────────────────
# 3. TRAIN MODELS
# ─────────────────────────────────────────────
lr = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
lr.fit(X_train_sc, y_train)
y_pred_lr = lr.predict(X_test_sc)

rf = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_split=4,
                             random_state=42, class_weight='balanced')
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

def metrics(y_true, y_pred, name):
    return {
        'Model':     name,
        'Accuracy':  accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Recall':    recall_score(y_true, y_pred),
        'F1-Score':  f1_score(y_true, y_pred),
    }

results = pd.DataFrame([
    metrics(y_test, y_pred_lr, 'Logistic Regression'),
    metrics(y_test, y_pred_rf, 'Random Forest'),
])

cv_lr = cross_val_score(lr, X_train_sc, y_train, cv=5).mean()
cv_rf = cross_val_score(rf, X_train,    y_train, cv=5).mean()
results['CV Accuracy'] = [cv_lr, cv_rf]

print("\n── Model Comparison ──────────────────────────────────")
print(results.to_string(index=False))
print("\n── Random Forest Classification Report ───────────────")
print(classification_report(y_test, y_pred_rf))

# ─────────────────────────────────────────────
# 4. VISUALISATIONS  (3×2 grid)
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14), facecolor=DARK)
fig.suptitle('TITANIC SURVIVAL PREDICTION  |  OptimusAutomate',
             fontsize=18, fontweight='bold', color=LIGHT, y=0.98)

gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.35)

# ── (A) Survival by Gender ──────────────────
ax1 = fig.add_subplot(gs[0, 0])
surv_sex = df.groupby('Sex')['Survived'].mean() * 100
bars = ax1.bar(surv_sex.index, surv_sex.values,
               color=[TEAL, GOLD], edgecolor=LIGHT, linewidth=0.6, width=0.5)
for b, v in zip(bars, surv_sex.values):
    ax1.text(b.get_x()+b.get_width()/2, v+1, f'{v:.1f}%',
             ha='center', fontsize=11, fontweight='bold', color=LIGHT)
ax1.set_title('Survival Rate by Gender', fontsize=11, pad=8, color=LIGHT)
ax1.set_ylabel('Survival Rate (%)', color=LIGHT)
ax1.set_ylim(0, 100)
ax1.grid(axis='y', alpha=0.3)

# ── (B) Survival by Class ───────────────────
ax2 = fig.add_subplot(gs[0, 1])
surv_class = df.groupby('Pclass')['Survived'].mean() * 100
colors_class = [GREEN, ORANGE, GOLD]
bars2 = ax2.bar([f'Class {i}' for i in surv_class.index], surv_class.values,
                color=colors_class, edgecolor=LIGHT, linewidth=0.6, width=0.5)
for b, v in zip(bars2, surv_class.values):
    ax2.text(b.get_x()+b.get_width()/2, v+1, f'{v:.1f}%',
             ha='center', fontsize=11, fontweight='bold', color=LIGHT)
ax2.set_title('Survival Rate by Pclass', fontsize=11, pad=8, color=LIGHT)
ax2.set_ylabel('Survival Rate (%)', color=LIGHT)
ax2.set_ylim(0, 100)
ax2.grid(axis='y', alpha=0.3)

# ── (C) Age Distribution ────────────────────
ax3 = fig.add_subplot(gs[0, 2])
ax3.hist(df[df['Survived']==0]['Age'].dropna(), bins=25, alpha=0.7,
         color=GOLD, label='Did Not Survive', edgecolor='none')
ax3.hist(df[df['Survived']==1]['Age'].dropna(), bins=25, alpha=0.7,
         color=TEAL, label='Survived', edgecolor='none')
ax3.set_title('Age Distribution by Survival', fontsize=11, pad=8, color=LIGHT)
ax3.set_xlabel('Age')
ax3.set_ylabel('Count')
ax3.legend(fontsize=9)
ax3.grid(axis='y', alpha=0.3)

# ── (D) Confusion Matrices side by side ─────
for idx, (cm_data, name, preds) in enumerate([
    (confusion_matrix(y_test, y_pred_lr), 'Logistic Regression', y_pred_lr),
    (confusion_matrix(y_test, y_pred_rf), 'Random Forest',       y_pred_rf),
]):
    ax = fig.add_subplot(gs[1, idx])
    im = ax.imshow(cm_data, cmap='Blues', aspect='auto')
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(['Predicted 0','Predicted 1'], fontsize=9, color=LIGHT)
    ax.set_yticklabels(['Actual 0','Actual 1'], fontsize=9, color=LIGHT)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm_data[i,j]), ha='center', va='center',
                    fontsize=14, fontweight='bold', color=DARK if cm_data[i,j]>cm_data.max()/2 else LIGHT)
    ax.set_title(f'Confusion Matrix\n{name}', fontsize=10, pad=8, color=LIGHT)
    ax.set_facecolor(MID)

# ── (E) Metrics Comparison ──────────────────
ax5 = fig.add_subplot(gs[1, 2])
metric_cols = ['Accuracy','Precision','Recall','F1-Score']
x = np.arange(len(metric_cols))
w = 0.35
ax5.bar(x - w/2, results.loc[0, metric_cols], w, label='Logistic Reg', color=TEAL,  alpha=0.85)
ax5.bar(x + w/2, results.loc[1, metric_cols], w, label='Random Forest', color=GOLD, alpha=0.85)
ax5.set_xticks(x)
ax5.set_xticklabels(metric_cols, fontsize=9, rotation=15, color=LIGHT)
ax5.set_ylim(0, 1.1)
ax5.set_title('Model Metrics Comparison', fontsize=11, pad=8, color=LIGHT)
ax5.legend(fontsize=9)
ax5.grid(axis='y', alpha=0.3)
for bar in ax5.patches:
    ax5.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
             f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=7.5, color=LIGHT)

# ── (F) Feature Importance ──────────────────
ax6 = fig.add_subplot(gs[2, :])
importances = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=True)
colors_fi = [TEAL if v >= importances.median() else ACCENT for v in importances.values]
bars_fi = ax6.barh(importances.index, importances.values, color=colors_fi, edgecolor='none')
ax6.set_title('Random Forest — Feature Importances', fontsize=12, pad=10, color=LIGHT)
ax6.set_xlabel('Importance Score', color=LIGHT)
ax6.grid(axis='x', alpha=0.3)
for bar, val in zip(bars_fi, importances.values):
    ax6.text(val + 0.002, bar.get_y()+bar.get_height()/2,
             f'{val:.3f}', va='center', fontsize=8.5, color=LIGHT)

plt.savefig('/mnt/user-data/outputs/titanic_survival_analysis.png',
            dpi=150, bbox_inches='tight', facecolor=DARK)
print("\n✅  Plot saved.")

# ─────────────────────────────────────────────
# 5. SUMMARY
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("  FINAL RESULTS SUMMARY")
print("="*60)
for _, row in results.iterrows():
    print(f"\n{row['Model']}")
    print(f"  Accuracy  : {row['Accuracy']:.4f}")
    print(f"  Precision : {row['Precision']:.4f}")
    print(f"  Recall    : {row['Recall']:.4f}")
    print(f"  F1-Score  : {row['F1-Score']:.4f}")
    print(f"  CV Acc    : {row['CV Accuracy']:.4f}")

winner = results.loc[results['F1-Score'].idxmax(), 'Model']
print(f"\n🏆  Best model by F1-Score: {winner}")
print("="*60)
