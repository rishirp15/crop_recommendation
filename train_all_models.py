"""
train_all_models.py
Run this ONCE before starting the Flask app.
It trains all 3 models and saves them to /models/

Usage:  python train_all_models.py
"""

import numpy as np, pandas as pd, joblib, json, os
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import warnings; warnings.filterwarnings('ignore')

np.random.seed(42)
BASE   = os.path.dirname(__file__)
DATA   = os.path.join(BASE, 'data')
MODELS = os.path.join(BASE, 'models')
os.makedirs(MODELS, exist_ok=True)

print("=" * 60)
print("  MahaCrop — Model Training Script")
print("=" * 60)

# ── MODEL 1: Crop Recommendation ─────────────────────────────
print("\n[1/3] Training Crop Recommendation Model (Model 1)...")
df = pd.read_csv(os.path.join(DATA, 'Crop_recommendation.csv'))
features = ['N','P','K','temperature','humidity','ph','rainfall']
le = LabelEncoder()
X = df[features].values
y = le.fit_transform(df['label'].values)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_tr = scaler.fit_transform(X_train)
X_te = scaler.transform(X_test)

rf  = RandomForestClassifier(n_estimators=300, max_depth=20, min_samples_split=2,
                              max_features='sqrt', random_state=42, n_jobs=-1)
xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8, random_state=42,
                    use_label_encoder=False, eval_metric='mlogloss', verbosity=0)
ada = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=3),
                          n_estimators=200, learning_rate=0.1, random_state=42)

print("  Training Random Forest...")
rf.fit(X_tr, y_train)
print("  Training XGBoost...")
xgb.fit(X_tr, y_train)
print("  Training AdaBoost...")
ada.fit(X_tr, y_train)

ensemble = VotingClassifier([('rf',rf),('xgb',xgb),('ada',ada)], voting='soft', weights=[2,2,1])
ensemble.fit(X_tr, y_train)

accs = {
    'rf_acc':       round(accuracy_score(y_test, rf.predict(X_te))*100, 2),
    'xgb_acc':      round(accuracy_score(y_test, xgb.predict(X_te))*100, 2),
    'ada_acc':      round(accuracy_score(y_test, ada.predict(X_te))*100, 2),
    'ensemble_acc': round(accuracy_score(y_test, ensemble.predict(X_te))*100, 2),
}
print(f"  RF: {accs['rf_acc']}%  XGB: {accs['xgb_acc']}%  "
      f"Ada: {accs['ada_acc']}%  Ensemble: {accs['ensemble_acc']}%")

pca = PCA(n_components=2, random_state=42)
pca.fit(scaler.transform(X))

joblib.dump(ensemble, os.path.join(MODELS, 'model1_ensemble.pkl'))
joblib.dump(rf,       os.path.join(MODELS, 'model1_rf.pkl'))
joblib.dump(xgb,      os.path.join(MODELS, 'model1_xgb.pkl'))
joblib.dump(ada,      os.path.join(MODELS, 'model1_ada.pkl'))
joblib.dump(scaler,   os.path.join(MODELS, 'model1_scaler.pkl'))
joblib.dump(le,       os.path.join(MODELS, 'model1_label_encoder.pkl'))
joblib.dump(pca,      os.path.join(MODELS, 'pca_2d.pkl'))
with open(os.path.join(MODELS, 'model_info.json'), 'w') as f:
    json.dump(accs, f, indent=2)
print("  ✅ Model 1 saved")

# ── MODEL 2: No training needed — pre-scored CSV ─────────────
print("\n[2/3] Model 2 (Regional Suitability) — pre-scored CSV, no training needed.")
m2 = pd.read_csv(os.path.join(DATA, 'model2_full_scored.csv'))
print(f"  ✅ {len(m2)} records loaded: {m2['District'].nunique()} districts × "
      f"{m2['Season'].nunique()} seasons × {m2['Crop'].nunique()} crops")

# ── MODEL 3: Fertilizer ───────────────────────────────────────
print("\n[3/3] Training Fertilizer Recommendation Model...")
fdf = pd.read_csv(os.path.join(DATA, 'fertilizer_recommendation.csv'))
fdf.columns = fdf.columns.str.strip()
fdf.rename(columns={'Temparature':'Temperature','Humidity ':'Humidity'}, inplace=True)

le_soil = LabelEncoder()
le_crop = LabelEncoder()
le_fert = LabelEncoder()
fdf['Soil_enc'] = le_soil.fit_transform(fdf['Soil Type'])
fdf['Crop_enc'] = le_crop.fit_transform(fdf['Crop Type'])
fdf['Fert_enc'] = le_fert.fit_transform(fdf['Fertilizer Name'])

feat_cols = ['Temperature','Humidity','Moisture','Soil_enc','Crop_enc',
             'Nitrogen','Potassium','Phosphorous']
Xf = fdf[feat_cols].values
yf = fdf['Fert_enc'].values

Xf_tr, Xf_te, yf_tr, yf_te = train_test_split(Xf, yf, test_size=0.2, random_state=42, stratify=yf)
fscaler = StandardScaler()
Xf_tr = fscaler.fit_transform(Xf_tr)
Xf_te = fscaler.transform(Xf_te)

frf  = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
fxgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42,
                     use_label_encoder=False, eval_metric='mlogloss', verbosity=0)
frf.fit(Xf_tr, yf_tr)
fxgb.fit(Xf_tr, yf_tr)

fens = VotingClassifier([('rf',frf),('xgb',fxgb)], voting='soft')
fens.fit(Xf_tr, yf_tr)
facc = accuracy_score(yf_te, fens.predict(Xf_te))
print(f"  Fertilizer Ensemble: {facc*100:.2f}%")

joblib.dump(fens,    os.path.join(MODELS, 'fert_model.pkl'))
joblib.dump(fscaler, os.path.join(MODELS, 'fert_scaler.pkl'))
joblib.dump(le_soil, os.path.join(MODELS, 'fert_le_soil.pkl'))
joblib.dump(le_crop, os.path.join(MODELS, 'fert_le_crop.pkl'))
joblib.dump(le_fert, os.path.join(MODELS, 'fert_le_fert.pkl'))

# Dosage table
DOSAGE = {
    'Urea':      'Apply 120–150 kg/ha in 2 splits: 50% at sowing, 50% at 30–45 days.',
    'DAP':       'Apply 100–120 kg/ha at sowing as basal dose.',
    '14-35-14':  'Apply 100 kg/ha at transplanting; suitable for P-deficient soils.',
    '28-28':     'Apply 80–100 kg/ha as basal; balanced N and P for mixed deficiencies.',
    '17-17-17':  'Apply 100–125 kg/ha as complex NPK; best for loamy, balanced soils.',
    '20-20':     'Apply 90–110 kg/ha basal; ideal when K is already sufficient.',
    '10-26-26':  'Apply 75–100 kg/ha at sowing; high P & K for oilseed and pulse crops.',
}
with open(os.path.join(DATA, 'dosage_table.json'), 'w') as f:
    json.dump(DOSAGE, f, indent=2)
print("  ✅ Model 3 saved")

print("\n" + "=" * 60)
print("  ✅ ALL MODELS TRAINED SUCCESSFULLY")
print("  Run the app:  cd app && python app.py")
print("=" * 60)
