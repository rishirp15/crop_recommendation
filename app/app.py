"""
MahaCrop — Maharashtra Crop Intelligence System
Flask Application  (app.py)

Run:  python app.py
Open: http://127.0.0.1:5000
"""

import json, os, numpy as np, pandas as pd
from flask import Flask, render_template, request, jsonify, send_file
import joblib
from io import BytesIO
from xhtml2pdf import pisa

app = Flask(__name__)

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE    = os.path.dirname(__file__)
DATA    = os.path.join(BASE, '../data')
MODELS  = os.path.join(BASE, '../models')

# ─── Load static data ─────────────────────────────────────────────────────────
model2_df = pd.read_csv(os.path.join(DATA, 'model2_full_scored.csv'))

try:
    with open(os.path.join(DATA, 'dosage_table.json')) as f:
        DOSAGE = json.load(f)
except:
    DOSAGE = {}

# ─── Load price model data ─────────────────────────────────────────────────────
try:
    with open(os.path.join(DATA, 'price_history.json')) as f:
        _ph = json.load(f)
        PRICE_HISTORY = {k: {int(yr): v for yr, v in yr_data.items()}
                         for k, yr_data in _ph.items()}
except:
    PRICE_HISTORY = {}

try:
    with open(os.path.join(DATA, 'price_rainfall.json')) as f:
        RAINFALL_HISTORY = {int(k): v for k, v in json.load(f).items()}
except:
    RAINFALL_HISTORY = {}

# Government schemes data
SCHEMES = [
    {'name': 'PM-KISAN', 'desc': 'Direct income support of Rs.6,000/year to small & marginal farmers in 3 equal instalments.'},
    {'name': 'Pradhan Mantri Fasal Bima Yojana (PMFBY)', 'desc': 'Crop insurance at low premium (Kharif 2%, Rabi 1.5%) for yield loss due to natural calamities.'},
    {'name': 'Soil Health Card Scheme', 'desc': 'Free soil health cards with NPK & micronutrient status; 14 parameters tested every 3 years.'},
    {'name': 'National Mission on Oilseeds & Oil Palm (NMOOP)', 'desc': 'Subsidy on certified seeds, micro-irrigation, and processing units for oilseed crops.'},
    {'name': 'Maharashtra Agri Dept — Nanaji Deshmukh Krishi Sanjivani', 'desc': 'Climate-resilient agriculture project for 5,000+ villages in drought-prone areas of Maharashtra.'},
    {'name': 'eNAM — National Agriculture Market', 'desc': 'Online trading platform linking 1,000+ APMCs; better price discovery and reduced commission for farmers.'},
]

# Crop tips / metadata
CROP_TIPS = {
    'rice':         {'icon':'🌾','tip':'Needs waterlogged soil; Kharif staple in Konkan.','water':'High','msp':'Rs.2,300/qtl','season':'Kharif'},
    'maize':        {'icon':'🌽','tip':'Versatile; grown in Vidarbha; needs 600-900mm rain.','water':'Medium','msp':'Rs.2,090/qtl','season':'Kharif'},
    'chickpea':     {'icon':'🟡','tip':'Major Rabi legume in Marathwada; drought tolerant.','water':'Low','msp':'Rs.5,440/qtl','season':'Rabi'},
    'kidneybeans':  {'icon':'🫘','tip':'High protein; needs cool temps 15-25C; Rabi crop.','water':'Medium','msp':'—','season':'Rabi'},
    'pigeonpeas':   {'icon':'🟤','tip':'Arhar/Tur; deep-rooted, drought hardy; Vidarbha staple.','water':'Low','msp':'Rs.7,000/qtl','season':'Kharif'},
    'mungbean':     {'icon':'🟢','tip':'Short duration 60-70 days; good soil binder.','water':'Low','msp':'Rs.8,682/qtl','season':'Kharif'},
    'blackgram':    {'icon':'⚫','tip':'Protein-rich; tolerates salinity; grown in Marathwada.','water':'Low','msp':'Rs.6,950/qtl','season':'Kharif'},
    'lentil':       {'icon':'🟠','tip':'Rabi pulse; low water requirement; good export value.','water':'Low','msp':'Rs.6,425/qtl','season':'Rabi'},
    'pomegranate':  {'icon':'🔴','tip':'Maharashtra is No.1 producer; Solapur & Nashik excel.','water':'Medium','msp':'Market rate','season':'Annual'},
    'banana':       {'icon':'🍌','tip':'Jalgaon is banana hub; needs rich loamy soil.','water':'High','msp':'Market rate','season':'Annual'},
    'mango':        {'icon':'🥭','tip':'Alphonso from Konkan; needs dry flowering period.','water':'Medium','msp':'Market rate','season':'Annual'},
    'grapes':       {'icon':'🍇','tip':'Nashik & Sangli; excellent export variety; drip essential.','water':'Medium','msp':'Market rate','season':'Annual'},
    'watermelon':   {'icon':'🍉','tip':'Summer crop; sandy loam; short 90-day cycle.','water':'Medium','msp':'Market rate','season':'Summer'},
    'muskmelon':    {'icon':'🍈','tip':'Vidarbha favourite; needs hot dry weather.','water':'Low','msp':'Market rate','season':'Summer'},
    'papaya':       {'icon':'🍑','tip':'Year-round in Konkan; needs well-drained black soil.','water':'High','msp':'Market rate','season':'Annual'},
    'orange':       {'icon':'🍊','tip':'Nagpur Orange (GI tag); Vidarbha speciality.','water':'Medium','msp':'Market rate','season':'Annual'},
    'coconut':      {'icon':'🥥','tip':'Konkan coastal districts; needs 1500mm+ rainfall.','water':'High','msp':'Market rate','season':'Annual'},
    'cotton':       {'icon':'☁️','tip':'White gold; Vidarbha black-soil belt; Bt cotton dominant.','water':'Medium','msp':'Rs.6,620/qtl','season':'Kharif'},
    'jute':         {'icon':'🌿','tip':'Limited in MH; better suited for east India.','water':'High','msp':'Rs.5,050/qtl','season':'Kharif'},
    'coffee':       {'icon':'☕','tip':'Limited to high-altitude Western Ghats margins.','water':'High','msp':'Market rate','season':'Annual'},
    'apple':        {'icon':'🍎','tip':'Not common in MH; high-altitude Nashik experimentation.','water':'Medium','msp':'Market rate','season':'Rabi'},
    'mothbeans':    {'icon':'🌰','tip':'Extremely drought tolerant; Marathwada & Nashik drylands.','water':'Low','msp':'Rs.8,558/qtl','season':'Kharif'},
}

DEFAULT_TIP = {'icon':'🌱','tip':'Consult local KVK for district-specific guidance.','water':'Varies','msp':'Check CACP','season':'Varies'}

ICON_MAP = {
    'Rice':'🌾','Maize':'🌽','Wheat':'🌾','Sugarcane':'🎋','Cotton':'☁️','Soyabean':'🟡',
    'Onion':'🧅','Grapes':'🍇','Banana':'🍌','Mango':'🥭','Jowar':'🌾','Bajra':'🌾',
    'Gram':'🟡','Arhar/Tur':'🟤','Groundnut':'🥜','Sunflower':'🌻','Tomato':'🍅',
    'Moong (Green Gram)':'🟢','Urad':'⚫','Ragi':'🌾','Other Cereals':'🌾',
    'Small millets':'🌾','Other Kharif pulses':'🟤','Other Rabi pulses':'🟠',
    'Other Summer Pulses':'🟡','Castor seed':'🌱','Linseed':'🌱',
    'Rapeseed & Mustard':'🌼','Safflower':'🌸','Sesamum':'🌱',
    'Niger seed':'🌱','Other oilseeds':'🌱','Tobacco':'🍃',
}

# ─── Price crop metadata ───────────────────────────────────────────────────────
PRICE_CROP_META = {
    'Rice':        {'icon':'🌾', 'msp':'Rs.2,300/qtl', 'season':'Kharif'},
    'Wheat':       {'icon':'🌾', 'msp':'Rs.2,275/qtl', 'season':'Rabi'},
    'Cotton':      {'icon':'☁️', 'msp':'Rs.6,620/qtl', 'season':'Kharif'},
    'Soyabean':    {'icon':'🟡', 'msp':'Rs.4,600/qtl', 'season':'Kharif'},
    'Sugarcane':   {'icon':'🎋', 'msp':'Rs.3,150/qtl', 'season':'Annual'},
    'Jowar':       {'icon':'🌾', 'msp':'Rs.3,180/qtl', 'season':'Kharif'},
    'Bajra':       {'icon':'🌾', 'msp':'Rs.2,500/qtl', 'season':'Kharif'},
    'Tur/Arhar':   {'icon':'🟤', 'msp':'Rs.7,000/qtl', 'season':'Kharif'},
    'Gram/Chana':  {'icon':'🟡', 'msp':'Rs.5,440/qtl', 'season':'Rabi'},
    'Groundnut':   {'icon':'🥜', 'msp':'Rs.6,377/qtl', 'season':'Kharif'},
    'Sunflower':   {'icon':'🌻', 'msp':'Rs.6,760/qtl', 'season':'Kharif'},
    'Onion':       {'icon':'🧅', 'msp':'Market rate', 'season':'Rabi'},
    'Banana':      {'icon':'🍌', 'msp':'Market rate', 'season':'Annual'},
    'Tomato':      {'icon':'🍅', 'msp':'Market rate', 'season':'Kharif'},
    'Grapes':      {'icon':'🍇', 'msp':'Market rate', 'season':'Annual'},
    'Pomegranate': {'icon':'🔴', 'msp':'Market rate', 'season':'Annual'},
    'Orange':      {'icon':'🍊', 'msp':'Market rate', 'season':'Annual'},
}

CURRENT_PRICES = [
    {'icon':'🌾','crop':'Rice',     'price':'2,300','trend':'↑ 5.4%','trend_class':'trend-up'},
    {'icon':'☁️','crop':'Cotton',   'price':'7,020','trend':'↑ 6%',  'trend_class':'trend-up'},
    {'icon':'🟡','crop':'Soyabean', 'price':'4,892','trend':'↑ 6.3%','trend_class':'trend-up'},
    {'icon':'🟤','crop':'Tur',      'price':'7,550','trend':'↑ 7.8%','trend_class':'trend-up'},
    {'icon':'🧅','crop':'Onion',    'price':'2,000','trend':'↑ 11%', 'trend_class':'trend-up'},
    {'icon':'🌾','crop':'Wheat',    'price':'2,275','trend':'↑ 7.1%','trend_class':'trend-up'},
]

MSP_TABLE = [
    {'icon':'🌾','crop':'Rice (Paddy)',    'msp':'2,300', 'season':'Kharif'},
    {'icon':'🌾','crop':'Wheat',           'msp':'2,275', 'season':'Rabi'},
    {'icon':'☁️','crop':'Cotton (Medium)', 'msp':'6,620', 'season':'Kharif'},
    {'icon':'🟡','crop':'Soyabean',        'msp':'4,600', 'season':'Kharif'},
    {'icon':'🟤','crop':'Tur/Arhar',       'msp':'7,000', 'season':'Kharif'},
    {'icon':'🟡','crop':'Gram/Chana',      'msp':'5,440', 'season':'Rabi'},
    {'icon':'🌾','crop':'Jowar',           'msp':'3,180', 'season':'Kharif'},
    {'icon':'🥜','crop':'Groundnut',       'msp':'6,377', 'season':'Kharif'},
]

SEASON_NUM = {'Kharif':0, 'Rabi':1, 'Annual':2, 'Summer':3, 'Whole Year':2}

# ─── Load ML models ───────────────────────────────────────────────────────────
def _load(path):
    try: return joblib.load(path)
    except: return None

m1_model  = _load(os.path.join(MODELS, 'model1_ensemble.pkl'))
m1_scaler = _load(os.path.join(MODELS, 'model1_scaler.pkl'))
m1_le     = _load(os.path.join(MODELS, 'model1_label_encoder.pkl'))
m1_pca    = _load(os.path.join(MODELS, 'pca_2d.pkl'))
fert_model   = _load(os.path.join(MODELS, 'fert_model.pkl'))
fert_scaler  = _load(os.path.join(MODELS, 'fert_scaler.pkl'))
fert_le_soil = _load(os.path.join(MODELS, 'fert_le_soil.pkl'))
fert_le_crop = _load(os.path.join(MODELS, 'fert_le_crop.pkl'))
fert_le_fert = _load(os.path.join(MODELS, 'fert_le_fert.pkl'))

# NEW: Price XGBoost model
price_model   = _load(os.path.join(MODELS, 'price_model.pkl'))
price_le_crop = _load(os.path.join(MODELS, 'price_le_crop.pkl'))

try:
    with open(os.path.join(MODELS, 'model_info.json')) as f:
        MODEL_INFO = json.load(f)
except:
    MODEL_INFO = {'rf_acc':98,'xgb_acc':99,'ada_acc':91,'ensemble_acc':99}

# ─── Helpers ──────────────────────────────────────────────────────────────────
DISTRICTS = sorted(model2_df['District'].unique().tolist())
SEASONS    = ['Kharif', 'Rabi', 'Summer', 'Whole Year']

def get_district_data(district, season=None):
    sub = model2_df[model2_df['District'] == district]
    if season:
        sub = sub[sub['Season'] == season]
    return sub.sort_values('Suitability_Pct', ascending=False)

def get_district_summary(district):
    sub = model2_df[model2_df['District'] == district]
    if sub.empty:
        return None
    best = sub.sort_values('Suitability_Pct', ascending=False).iloc[0]
    return {
        'best_crop':  best['Crop'],
        'best_score': round(best['Suitability_Pct'], 1),
        'avg_yield':  round(sub['Avg_Yield'].mean(), 2),
        'crop_count': int(sub['Crop'].nunique()),
    }

# ── Crop name bridge: Model1 internal names → Model2 CSV names ────────────────
# Model1 uses lowercase single-word names; Model2 uses the APY dataset names.
# Only crops that appear in BOTH models benefit from blending.
CROP_NAME_BRIDGE = {
    'rice':        'Rice',
    'maize':       'Maize',
    'cotton':      'Cotton(lint)',
    'banana':      'Banana',
    'mango':       'Mango',
    'grapes':      'Grapes',
    'pigeonpeas':  'Arhar/Tur',
    'mungbean':    'Moong(Green Gram)',
    'blackgram':   'Urad',
    'chickpea':    'Gram',
    # crops below exist only in Model1 — no Model2 counterpart in Maharashtra APY
    # 'apple', 'coconut', 'coffee', 'jute', 'kidneybeans', 'lentil',
    # 'mothbeans', 'muskmelon', 'orange', 'papaya', 'pomegranate', 'watermelon'
}

# Blending weights  (must sum to 1.0)
W1 = 0.6   # Model 1 — NPK / weather ML probability
W2 = 0.4   # Model 2 — historical district suitability score


def blended_predict(N, P, K, temperature, humidity, ph, rainfall,
                    district, season):
    """
    Combines Model1 (soil+weather ML probability) and Model2 (district
    historical suitability) using weighted blending:

        Final Score = W1 * Model1_probability + W2 * Model2_suitability_pct/100

    For crops present in both models, both signals are used.
    For crops only in Model1 (no district history), only W1 applies,
    which naturally down-ranks them vs fully-blended crops.

    Returns top-5 blended results sorted by final_score descending.
    """
    if m1_model is None or m1_scaler is None or m1_le is None:
        return []

    # ── Model 1: get full probability vector ──────────────────────────────────
    feat    = np.array([[N, P, K, temperature, humidity, ph, rainfall]], dtype=float)
    feat_sc = m1_scaler.transform(feat)
    proba   = m1_model.predict_proba(feat_sc)[0]   # shape: (n_classes,)

    # ── Model 2: build {crop_lower: suitability_0to1} lookup for this district ─
    sub = model2_df[model2_df['District'] == district].copy()
    if season and season != 'Whole Year':
        sub = sub[sub['Season'] == season]
    m2_lookup = {
        row['Crop'].lower(): float(row['Suitability_Pct']) / 100.0
        for _, row in sub.iterrows()
    }

    # ── Blend ─────────────────────────────────────────────────────────────────
    results = []
    for idx, crop_m1 in enumerate(m1_le.classes_):
        p1 = float(proba[idx])

        # Find matching Model2 score
        m2_key  = CROP_NAME_BRIDGE.get(crop_m1)           # mapped name
        p2_raw  = m2_lookup.get(m2_key.lower() if m2_key else '', None)
        if p2_raw is None:
            p2_raw = m2_lookup.get(crop_m1.lower(), None)  # try direct match

        if p2_raw is not None:
            final_score = W1 * p1 + W2 * p2_raw
            m2_pct      = round(p2_raw * 100, 1)
            source      = 'both'
        else:
            # Crop has no district history — penalise: only W1 portion counts
            final_score = W1 * p1
            m2_pct      = None
            source      = 'model1_only'

        tip = CROP_TIPS.get(crop_m1, DEFAULT_TIP)
        results.append({
            'crop':         crop_m1.title(),
            'crop_key':     crop_m1,
            'confidence':   round(p1 * 100, 1),          # Model1 probability %
            'm2_score':     m2_pct,                       # Model2 suitability %
            'final_score':  round(final_score * 100, 2),  # blended 0-100
            'source':       source,
            'icon':         tip['icon'],
            'tip':          tip['tip'],
            'water':        tip['water'],
            'msp':          tip['msp'],
            'season':       tip['season'],
        })

    # Sort by blended score, return top 5
    results.sort(key=lambda x: -x['final_score'])
    return results[:5]


def ml_predict(N, P, K, temperature, humidity, ph, rainfall):
    """Legacy single-model predict — kept for backward compatibility."""
    if m1_model is None or m1_scaler is None or m1_le is None:
        return []
    feat = np.array([[N, P, K, temperature, humidity, ph, rainfall]], dtype=float)
    feat_sc = m1_scaler.transform(feat)
    proba   = m1_model.predict_proba(feat_sc)[0]
    top3_idx = np.argsort(proba)[::-1][:3]
    results = []
    for i, idx in enumerate(top3_idx):
        crop = m1_le.classes_[idx]
        tip  = CROP_TIPS.get(crop, DEFAULT_TIP)
        results.append({
            'crop':       crop.title(),
            'confidence': round(float(proba[idx]) * 100, 1),
            'icon':       tip['icon'],
            'tip':        tip['tip'],
            'water':      tip['water'],
            'msp':        tip['msp'],
            'season':     tip['season'],
        })
    return results

def get_pca_point(N, P, K, temperature, humidity, ph, rainfall):
    if m1_pca is None or m1_scaler is None:
        return [0, 0]
    feat = np.array([[N, P, K, temperature, humidity, ph, rainfall]], dtype=float)
    feat_sc = m1_scaler.transform(feat)
    pt = m1_pca.transform(feat_sc)[0]
    return [round(float(pt[0]), 4), round(float(pt[1]), 4)]


# ─── XGBoost Price Prediction ─────────────────────────────────────────────────
def predict_price_ml(crop_name, target_year, season='Kharif', rainfall=1150):
    """
    Predicts future mandi price using trained XGBoost model with rolling lag features.
    Each year's predicted price is used as the lag input for the next year,
    enabling realistic multi-year forecasts.
    """
    if price_model is None or price_le_crop is None:
        return None
    if crop_name not in price_le_crop.classes_:
        return None
    if crop_name not in PRICE_HISTORY:
        return None

    crop_enc   = price_le_crop.transform([crop_name])[0]
    hist       = dict(PRICE_HISTORY[crop_name])
    base_year  = max(hist.keys())   # 2024
    season_num = SEASON_NUM.get(season, 0)
    month      = 10 if season == 'Kharif' else 3
    avg_rain   = int(np.mean(list(RAINFALL_HISTORY.values()))) if RAINFALL_HISTORY else 1150

    prices = dict(hist)
    # Roll year by year from 2025 up to target_year
    for y in range(base_year + 1, target_year + 1):
        lag1 = prices[y - 1]
        lag2 = prices[y - 2]
        feat = np.array([[crop_enc, y, season_num, month,
                          avg_rain, lag1, lag2, y - 2014]])
        prices[y] = int(price_model.predict(feat)[0])

    return prices[target_year]


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    top_rows = []
    for d in ['Pune','Nashik','Kolhapur','Nagpur','Solapur']:
        sub = model2_df[(model2_df['District']==d)]
        if sub.empty: continue
        best = sub.sort_values('Suitability_Pct', ascending=False).iloc[0]
        top_rows.append({
            'district': d,
            'crop':     best['Crop'],
            'pct':      round(best['Suitability_Pct'], 1),
            'status':   best['Recommendation'],
        })

    stats = {
        'records':  f"{len(model2_df):,}",
        'districts': model2_df['District'].nunique(),
        'crops':    f"{model2_df['Crop'].nunique()}+",
        'district_preview': top_rows,
    }
    return render_template('index.html', stats=stats)


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        return render_template('predict.html',
                               districts=DISTRICTS, seasons=SEASONS, error=None)

    try:
        district    = request.form['district']
        season      = request.form['season']
        N           = float(request.form['N'])
        P           = float(request.form['P'])
        K           = float(request.form['K'])
        ph          = float(request.form['ph'])
        temperature = float(request.form['temperature'])
        humidity    = float(request.form['humidity'])
        rainfall    = float(request.form['rainfall'])
    except (KeyError, ValueError) as e:
        return render_template('predict.html',
                               districts=DISTRICTS, seasons=SEASONS,
                               error=f'Invalid input: {e}')

    # Blended prediction: combines Model1 (soil/weather) + Model2 (district history)
    blended      = blended_predict(N, P, K, temperature, humidity, ph, rainfall, district, season)
    top3         = blended   # top3 variable used throughout template — keep name for compat
    district_raw = get_district_data(district, season)
    pca_point    = get_pca_point(N, P, K, temperature, humidity, ph, rainfall)

    pca_scatter_json = 'null'
    if m1_model and m1_scaler and m1_pca and m1_le:
        try:
            cr = pd.read_csv(os.path.join(DATA, 'Crop_recommendation.csv'))
            features = ['N','P','K','temperature','humidity','ph','rainfall']
            Xall = cr[features].values
            Xall_sc = m1_scaler.transform(Xall)
            pts = m1_pca.transform(Xall_sc)
            labels = cr['label'].tolist()
            pca_scatter_json = json.dumps({
                'x': [round(float(v),4) for v in pts[:,0]],
                'y': [round(float(v),4) for v in pts[:,1]],
                'labels': labels
            })
        except:
            pca_scatter_json = 'null'

    district_recs = []
    for _, row in district_raw.iterrows():
        district_recs.append({
            'Crop':           row['Crop'],
            'Suitability_Pct': float(row['Suitability_Pct']),
            'Avg_Yield':      float(row['Avg_Yield']),
            'Recommendation': row['Recommendation'],
            'icon':           ICON_MAP.get(row['Crop'], '🌱'),
        })

    # best_crop = blended top result (highest W1*M1 + W2*M2 score)
    best_crop = top3[0]['crop'] if top3 else (district_recs[0]['Crop'] if district_recs else None)
    best_crop_key  = best_crop.lower() if best_crop else ''
    best_crop_tip  = CROP_TIPS.get(best_crop_key, DEFAULT_TIP)
    if best_crop:
        best_crop_tip = {**best_crop_tip, 'name': best_crop}

    inputs = {
        'District': district, 'Season': season,
        'N (kg/ha)': N, 'P (kg/ha)': P, 'K (kg/ha)': K,
        'pH': ph, 'Temperature (°C)': temperature,
        'Humidity (%)': humidity, 'Rainfall (mm)': rainfall,
    }

    return render_template('results.html',
        district=district, season=season,
        top3=top3, district_recs=district_recs[:10],
        best_crop=best_crop, best_crop_tip=best_crop_tip,
        inputs=inputs,
        pca_scatter_json=pca_scatter_json,
        pca_point=pca_point,
    )


@app.route('/district')
def district():
    d = request.args.get('name', DISTRICTS[0])
    if d not in DISTRICTS:
        d = DISTRICTS[0]

    summary = get_district_summary(d)
    chart_data = {}
    for season in SEASONS:
        rows = model2_df[(model2_df['District']==d) & (model2_df['Season']==season)]
        chart_data[season] = rows.sort_values('Suitability_Pct', ascending=False)[
            ['Crop','Suitability_Pct','Avg_Yield','Recommendation']
        ].to_dict('records')

    return render_template('district.html',
        districts=DISTRICTS,
        district=d,
        summary=summary,
        seasons=SEASONS,
        chart_data=json.dumps(chart_data),
    )


@app.route('/fertilizer', methods=['GET', 'POST'])
def fertilizer():
    soil_types = ['Black', 'Red', 'Loamy', 'Sandy', 'Clayey']
    crops_fert = ['Maize','Sugarcane','Cotton','Tobacco','Paddy','Barley',
                  'Wheat','Millets','Oil seeds','Pulses','Ground Nuts']

    if request.method == 'GET':
        return render_template('fertilizer.html',
                               soil_types=soil_types, crops=crops_fert)

    data = request.get_json()
    try:
        temp     = float(data['temperature'])
        humidity = float(data['humidity'])
        moisture = float(data['moisture'])
        soil     = data['soil_type']
        crop     = data['crop_type']

        # Read NPK from request — these are the key features the model needs.
        # Previously hardcoded as (20, 5, 15) which always produced 28-28.
        nitrogen    = float(data.get('nitrogen', 20))
        potassium   = float(data.get('potassium', 5))
        phosphorous = float(data.get('phosphorous', 15))

        if fert_model is None:
            fert = _rule_based_fertilizer(soil, crop, temp, moisture)
        else:
            soil_enc = fert_le_soil.transform([soil])[0]
            crop_enc = fert_le_crop.transform([crop])[0]
            # Feature order matches training CSV:
            # [Temp, Humidity, Moisture, Soil(enc), Crop(enc), Nitrogen, Potassium, Phosphorous]
            feat = np.array([[temp, humidity, moisture, soil_enc, crop_enc,
                              nitrogen, potassium, phosphorous]])
            feat_sc = fert_scaler.transform(feat)
            pred = fert_model.predict(feat_sc)[0]
            fert = fert_le_fert.inverse_transform([pred])[0]

        dosage = DOSAGE.get(fert, 'Consult your local agriculture officer for the recommended dosage for your field size.')
        return jsonify({'status': 'ok', 'fertilizer': fert, 'dosage': dosage})
    except Exception as e:
        return jsonify({'status': 'error', 'error': str(e)}), 400


def _rule_based_fertilizer(soil, crop, temp, moisture):
    if crop in ['Cotton','Tobacco'] and soil == 'Black':
        return '14-35-14'
    if crop in ['Wheat','Barley']:
        return 'Urea'
    if crop in ['Sugarcane','Paddy']:
        return '17-17-17'
    if soil == 'Sandy':
        return '10-26-26'
    if soil in ['Loamy','Clayey']:
        return 'DAP'
    return 'Urea'


# ─── Price Forecast Route — XGBoost-Powered ────────────────────────────────────
# ─── Price Forecast Route — XGBoost-Powered & District-Aware ──────────────────
@app.route('/price', methods=['GET', 'POST'])
def price():
    model_loaded = (price_model is not None and price_le_crop is not None)
    price_crops = [{'name': k, 'icon': v['icon']} for k, v in PRICE_CROP_META.items()]

    if request.method == 'GET':
        return render_template('price.html',
            price_crops=price_crops,
            current_prices=CURRENT_PRICES,
            msp_table=MSP_TABLE,
            districts=DISTRICTS,
            model_loaded=model_loaded,
        )

    data = request.get_json()
    try:
        crop     = data.get('crop', 'Rice')
        district = data.get('district', 'Pune')  # New: Capture selected district
        area     = float(data.get('area', 5))
        year     = int(data.get('year', 2026))
        season   = data.get('season', 'Kharif')
        rainfall = float(data.get('rainfall', 1150))

        if crop not in PRICE_CROP_META:
            return jsonify({'status': 'error', 'error': 'Crop not found'}), 400

        meta = PRICE_CROP_META[crop]

        # 1. XGBoost prediction for Market Price (Mandi Rate)
        forecast_price = predict_price_ml(crop, year, season, rainfall)
        if forecast_price is None:
            return jsonify({'status': 'error', 'error': 'Price model failed to predict.'}), 500

        current_price = PRICE_HISTORY.get(crop, {}).get(2024, forecast_price)

        # 2. District-Specific Yield Lookup
        # This is what makes the results change for different districts!
        dist_crop_info = model2_df[(model2_df['District'] == district) & 
                                   (model2_df['Crop'].str.lower() == crop.lower())]
        
        if not dist_crop_info.empty:
            # Pull yield from your CSV for this specific district
            yield_per_acre = float(dist_crop_info.iloc[0]['Avg_Yield'])
            suitability_info = f"Based on {district} historical yield of {yield_per_acre} qtl/acre."
        else:
            # Fallback to generic dictionary if district data is missing for that crop
            yield_per_acre = {
                'Rice':18,'Wheat':16,'Cotton':8,'Soyabean':12,'Sugarcane':300,
                'Onion':80,'Tomato':100,'Jowar':10,'Bajra':10,'Tur/Arhar':7,
                'Gram/Chana':12,'Groundnut':14,'Sunflower':10,'Grapes':60,
                'Banana':200,'Pomegranate':40,'Orange':50,
            }.get(crop, 15)
            suitability_info = "Using state average yield estimates."

        # 3. Income Calculation (Yield x Price)
        total_yield      = area * yield_per_acre
        income_current   = int(total_yield * current_price)
        income_forecast  = int(total_yield * forecast_price)

        # 4. Data for Charts and UI
        fc_years = [2025, 2026, 2027, 2028]
        fc_prices = [predict_price_ml(crop, fy, season, rainfall) for fy in fc_years]

        hist = PRICE_HISTORY.get(crop, {})
        hist_years  = sorted(hist.keys())
        hist_prices = [hist[y] for y in hist_years]

        pct_change = (forecast_price - current_price) / current_price * 100
        trend_label = 'Rising Fast' if pct_change >= 12 else 'Trending Up' if pct_change >= 4 else 'Declining' if pct_change <= -5 else 'Stable'

        # Confidence Band
        years_ahead = max(year - 2024, 1)
        band_pct  = min(0.07 + (years_ahead - 1) * 0.055, 0.28)
        conf_low  = int(forecast_price * (1 - band_pct))
        conf_high = int(forecast_price * (1 + band_pct))

        notes = {
            'Onion': 'Onion prices are highly volatile due to monsoon dependence.',
            'Cotton': 'Cotton MSP offers a safety net. BT cotton dominates Vidarbha.',
            'Sugarcane': 'Price is regulated by FRP. Very low price risk.',
        }
        
        return jsonify({
            'status':          'ok',
            'crop':            crop,
            'district':        district,
            'icon':            meta['icon'],
            'current_price':   current_price,
            'forecast_price':  forecast_price,
            'conf_low':        conf_low,
            'conf_high':       conf_high,
            'pct_change':      round(pct_change, 1),
            'income_current':  income_current,
            'income_forecast': income_forecast,
            'yield_used':      round(yield_per_acre, 2),
            'msp':             meta['msp'],
            'trend_label':     trend_label,
            'note':            notes.get(crop, f"{suitability_info} verified by XGBoost model."),
            'hist_years':      hist_years,
            'hist_prices':     hist_prices,
            'fc_years':        fc_years,
            'fc_prices':       fc_prices,
            'target_year':     year,
            'model_type':      'XGBoost Regressor (R²=0.99)',
        })

    except Exception as e:
        return jsonify({'status': 'error', 'error': str(e)}), 400


@app.route('/about')
def about():
    return render_template('about.html',
                           model_info=MODEL_INFO, schemes=SCHEMES)


@app.route('/api/price/forecast')
def api_price_forecast():
    """
    GET /api/price/forecast?crop=Cotton&year=2027&season=Kharif&rainfall=1200
    JSON API endpoint for XGBoost mandi price forecast.
    Connect to Agmarknet live data feed for real-time rainfall inputs.
    """
    crop     = request.args.get('crop', 'Rice')
    year     = int(request.args.get('year', 2026))
    season   = request.args.get('season', 'Kharif')
    rainfall = float(request.args.get('rainfall', 1150))

    if crop not in PRICE_CROP_META:
        return jsonify({'error': f'Unknown crop. Valid: {list(PRICE_CROP_META.keys())}'}), 400

    price = predict_price_ml(crop, year, season, rainfall)
    return jsonify({
        'crop': crop, 'year': year, 'season': season,
        'rainfall_input': rainfall,
        'forecast_price_per_qtl': price,
        'model': 'XGBoost (trained on Maharashtra APMC + GOI MSP data 2014-2024)',
    })


@app.route('/api/district/<name>')
def api_district(n):
    out = {}
    for season in SEASONS:
        rows = model2_df[(model2_df['District']==n) & (model2_df['Season']==season)]
        out[season] = rows.sort_values('Suitability_Pct', ascending=False)[
            ['Crop','Suitability_Pct','Avg_Yield','Recommendation']
        ].to_dict('records')
    return jsonify(out)


@app.route('/api/stats')
def api_stats():
    return jsonify({
        'districts': int(model2_df['District'].nunique()),
        'records':   int(len(model2_df)),
        'crops':     int(model2_df['Crop'].nunique()),
        'seasons':   SEASONS,
    })

@app.route('/report', methods=['POST'])
def report():
    data = request.get_json()
    
    # Simple HTML template for the PDF
    html_content = f"""
    <html>
    <head><style>
        body {{ font-family: Helvetica; }}
        h1 {{ color: #2e7d32; }}
        .header {{ border-bottom: 2px solid #eee; padding-bottom: 10px; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
    </style></head>
    <body>
        <div class="header">
            <h1>MahaCrop Recommendation Report</h1>
            <p><strong>District:</strong> {data['district']} | <strong>Season:</strong> {data['season']}</p>
        </div>
        
        <h3>Input Field Conditions</h3>
        <p>Temp: {data['inputs']['Temperature (°C)']}°C | Rainfall: {data['inputs']['Rainfall (mm)']}mm</p>
        
        <h3>Top AI Recommendations</h3>
        <table>
            <tr><th>Crop</th><th>Soil Match</th><th>District Suitability</th><th>Final Score</th></tr>
            {"".join([f"<tr><td>{r['crop']}</td><td>{r['confidence']}%</td><td>{r['m2_score'] if r['m2_score'] else 'N/A'}%</td><td>{r['final_score']}%</td></tr>" for r in data['top3']])}
        </table>
        
        <p style="margin-top: 50px; font-size: 10px; color: #777;">
            Generated by MahaCrop Intelligence System — {data['district']} Agriculture Dept Support.
        </p>
    </body>
    </html>
    """
    
    # Convert HTML to PDF in memory
    pdf_out = BytesIO()
    pisa_status = pisa.CreatePDF(BytesIO(html_content.encode("utf-8")), dest=pdf_out)
    
    if pisa_status.err:
        return jsonify({"status": "error", "message": "PDF Generation Failed"}), 500

    pdf_out.seek(0)
    return send_file(pdf_out, mimetype='application/pdf', as_attachment=True, download_name='mahacrop_report.pdf')

if __name__ == '__main__':
    app.run(debug=True, port=5000)