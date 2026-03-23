import os
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=10000)
# -------------------------------------------------------------------
# PATHS
# -------------------------------------------------------------------
# This assumes your folder structure is:
# YOUR_PROJECT_FOLDER/
# ├── app.py
# ├── templates/index.html
# ├── static/style.css
# └── ml modeling/saved_models/
#     ├── best_model.joblib
#     ├── scaler.joblib
#     └── model_meta.joblib

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, 'saved_models')

COST_MODEL_PATH = os.path.join(MODEL_DIR, 'best_model.joblib')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.joblib')
META_PATH = os.path.join(MODEL_DIR, 'model_meta.joblib')

# -------------------------------------------------------------------
# FEATURE METADATA
# (label, unit, min, max, default, step, tooltip)
# -------------------------------------------------------------------
FEATURE_META = {
    # Building basics
    'Storey':        ('Number of Storeys',      '',      1,      5,       2,     1,  'Number of building storeys (1-5)'),
    'Classroom':     ('Number of Classrooms',   '',      1,     20,       4,     1,  'Number of classrooms in the building'),

    # Architectural quantities
    'Plaster':       ('Plaster Area',           'sq.m.', 0,  10000,     500,   10,  'Plaster area in square metres'),
    'Glazed Tiles':  ('Glazed Tiles Area',      'sq.m.', 0,   5000,     100,   10,  'Glazed tile area in square metres'),
    'Paint Masonry': ('Painting - Masonry',     'sq.m.', 0,  15000,    1500,   10,  'Masonry painting area in square metres'),
    'Paint Wood':    ('Painting - Wood',        'sq.m.', 0,   5000,     200,   10,  'Wood painting area in square metres'),
    'Paint Metal':   ('Painting - Metal',       'sq.m.', 0,   5000,     100,   10,  'Metal painting area in square metres'),
    'CHB 100mm':     ('CHB Wall 100mm',         'sq.m.', 0,   5000,     300,   10,  'Concrete hollow block 100mm wall area in sq.m.'),
    'CHB 150mm':     ('CHB Wall 150mm',         'sq.m.', 0,   5000,     200,   10,  'Concrete hollow block 150mm wall area in sq.m.'),
}

ARCH_BUDGET_STATS = {
    'min': 3970640.89,
    'mean': 10891004.26,
    'max': 29402380.61,
}

def get_meta(feat):
    if feat in FEATURE_META:
        return FEATURE_META[feat]
    return (feat, '', 0, 100000, 0, 1, f'Feature: {feat}')

def group_features(features):
    building_keys = ['Storey', 'Classroom']
    wall_keys = ['Plaster', 'CHB 100mm', 'CHB 150mm']
    tile_keys = ['Glazed Tiles']
    paint_keys = ['Paint Masonry', 'Paint Wood', 'Paint Metal']

    groups = {}

    bldg = [f for f in features if f in building_keys]
    if bldg:
        groups['Building Information'] = bldg

    wall = [f for f in features if f in wall_keys]
    if wall:
        groups['Wall Works'] = wall

    tile = [f for f in features if f in tile_keys]
    if tile:
        groups['Tile Works'] = tile

    paint = [f for f in features if f in paint_keys]
    if paint:
        groups['Painting Works'] = paint

    accounted = set(bldg + wall + tile + paint)
    others = [f for f in features if f not in accounted]
    if others:
        groups['Other Features'] = others

    return groups

# -------------------------------------------------------------------
# LOAD MODEL ON STARTUP
# -------------------------------------------------------------------
model = None
scaler = None
meta = None
feature_columns = []
needs_scaling = False
load_error = None

try:
    model = joblib.load(COST_MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    meta = joblib.load(META_PATH)
    feature_columns = meta['features']
    needs_scaling = meta['model_name'] not in ['Random Forest', 'Gradient Boosting']
except Exception as e:
    load_error = str(e)

# -------------------------------------------------------------------
# ROUTES
# -------------------------------------------------------------------
@app.route('/')
def index():
    grouped = group_features(feature_columns) if feature_columns else {}
    return render_template(
        'index.html',
        groups=grouped,
        feature_meta=FEATURE_META,
        get_meta=get_meta,
        stats=ARCH_BUDGET_STATS,
        meta=meta,
        load_error=load_error
    )

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({
            'success': False,
            'error': 'Model not loaded. Check your model file paths and required files.'
        }), 400

    try:
        values = []
        for feat in feature_columns:
            raw_value = request.form.get(feat, 0)
            values.append(float(raw_value))

        X_input = pd.DataFrame([values], columns=feature_columns)

        if needs_scaling and scaler is not None:
            X_pred = pd.DataFrame(
                scaler.transform(X_input),
                columns=feature_columns
            )
        else:
            X_pred = X_input

        prediction = model.predict(X_pred.values)[0]

        dataset_name = meta.get('dataset', 'Unknown Dataset') if meta else 'Unknown Dataset'

        return jsonify({
            'success': True,
            'prediction': float(prediction),
            'formatted_prediction': f"PHP {prediction:,.2f}",
            'dataset': dataset_name
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Prediction failed: {str(e)}'
        }), 400

# -------------------------------------------------------------------
# ENTRY POINT
# -------------------------------------------------------------------
if __name__ == '__main__':
    app.run(debug=True)
