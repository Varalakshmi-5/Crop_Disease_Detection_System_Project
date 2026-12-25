"""
Crop Disease Detector — main Flask application (multi-page layout).

Pages:
  /               → dashboard
  /single         → single prediction upload page
  /do-predict     → POST handler → saves result to session → redirect /result
  /result         → single result page
  /batch          → batch upload page
  /do-batch       → POST handler → saves results to session → redirect /batch-result
  /batch-result   → batch results page
  /login /register /logout /forgot-password /reset-password /admin  (from auth blueprint)
"""

import os, uuid, traceback, random, json
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from werkzeug.utils import secure_filename
import numpy as np
from tensorflow import keras
from PIL import Image, ImageOps

from auth import auth_bp, init_db, login_required

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.secret_key = 'crop-disease-secret-key'

init_db()
app.register_blueprint(auth_bp)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# ── Disease knowledge base ────────────────────────────────────────────────────

DISEASE_DB = {
    'Tomato_Early_blight': {
        'description': 'Fungal disease causing concentric rings on leaves',
        'symptoms': 'Brown spots with concentric rings, yellowing leaves, defoliation',
        'conditions': 'Warm, humid weather (20–30 °C), high moisture',
        'impact': 'Reduced yield up to 50 %, poor fruit quality'
    },
    'Tomato_Late_blight': {
        'description': 'Devastating fungal disease affecting leaves and fruits',
        'symptoms': 'Water-soaked lesions, white mold, rapid plant death',
        'conditions': 'Cool, wet weather (10–24 °C), high humidity',
        'impact': 'Complete crop loss possible if untreated'
    },
    'Tomato_healthy': {
        'description': 'Healthy plant with no disease symptoms',
        'symptoms': 'Vibrant green leaves, strong stem, normal growth',
        'conditions': 'Ideal growing conditions',
        'impact': 'Optimal yield and quality'
    },
    'Tomato_Bacterial_spot': {
        'description': 'Bacterial infection causing leaf spots and fruit damage',
        'symptoms': 'Small water-soaked spots, leaf yellowing, fruit lesions',
        'conditions': 'Warm, humid conditions with rain',
        'impact': 'Reduced yield and fruit quality'
    },
    'Tomato_Leaf_Mold': {
        'description': 'Fungal disease affecting tomato leaves',
        'symptoms': 'Yellow spots on upper leaves, gray mold underneath',
        'conditions': 'High humidity, poor air circulation',
        'impact': 'Reduced photosynthesis and yield'
    },
    'Tomato_Septoria_leaf_spot': {
        'description': 'Fungal disease causing circular spots with gray centers',
        'symptoms': 'Circular spots with dark borders, yellowing leaves',
        'conditions': 'Warm, humid weather with prolonged leaf wetness',
        'impact': 'Reduced photosynthesis and yield'
    },
    'Tomato_Spider_mites_Two_spotted_spider_mite': {
        'description': 'Mite infestation causing stippling on leaves',
        'symptoms': 'Fine webbing, stippled leaves, bronzing, leaf drop',
        'conditions': 'Hot, dry weather, drought stress',
        'impact': 'Defoliation and reduced yield'
    },
    'Tomato__Target_Spot': {
        'description': 'Fungal disease producing target-like lesions',
        'symptoms': 'Circular lesions with concentric rings on leaves and fruit',
        'conditions': 'Warm, wet weather (24–30 °C)',
        'impact': 'Up to 30 % yield loss'
    },
    'Potato___Early_blight': {
        'description': 'Common fungal disease in potato crops',
        'symptoms': 'Dark spots with target pattern, yellow leaves',
        'conditions': 'Warm temperatures with alternating wet/dry periods',
        'impact': 'Reduced tuber size and quantity'
    },
    'Potato___Late_blight': {
        'description': 'Serious disease that caused the Irish Potato Famine',
        'symptoms': 'Water-soaked lesions, rapid spreading, foul odor',
        'conditions': 'Cool, moist weather (7–21 °C)',
        'impact': 'Complete destruction of crop possible'
    },
    'Potato___healthy': {
        'description': 'Healthy potato plant with no disease symptoms',
        'symptoms': 'Green foliage, normal growth, healthy tubers',
        'conditions': 'Optimal growing environment',
        'impact': 'Good yield and quality'
    },
    'Pepper__bell___Bacterial_spot': {
        'description': 'Bacterial disease affecting pepper plants',
        'symptoms': 'Small water-soaked spots, leaf yellowing, fruit lesions',
        'conditions': 'Warm, wet weather, splashing water',
        'impact': 'Reduced fruit quality and marketability'
    },
    'Pepper__bell___healthy': {
        'description': 'Healthy pepper plant with no disease symptoms',
        'symptoms': 'Green foliage, normal growth, healthy fruits',
        'conditions': 'Optimal growing environment',
        'impact': 'Good yield and quality'
    },
}

PESTICIDE_DB = {
    'Tomato_Early_blight': [
        {'name': 'Chlorothalonil',  'type': 'Fungicide',           'dosage': '2 ml/L',   'frequency': 'Every 7–10 days'},
        {'name': 'Mancozeb',        'type': 'Fungicide',           'dosage': '2.5 g/L',  'frequency': 'Every 10 days'},
    ],
    'Tomato_Late_blight': [
        {'name': 'Metalaxyl',       'type': 'Systemic Fungicide',  'dosage': '1.5 g/L',  'frequency': 'Every 5–7 days'},
        {'name': 'Copper hydroxide','type': 'Protective Fungicide','dosage': '3 g/L',    'frequency': 'Weekly'},
    ],
    'Tomato_Bacterial_spot': [
        {'name': 'Copper hydroxide','type': 'Bactericide',         'dosage': '3 g/L',    'frequency': 'Every 7 days'},
        {'name': 'Bacillus subtilis','type': 'Biological control', 'dosage': '5 g/L',    'frequency': 'Every 10 days'},
    ],
    'Tomato_Leaf_Mold': [
        {'name': 'Chlorothalonil',  'type': 'Fungicide',           'dosage': '2 ml/L',   'frequency': 'Every 7–10 days'},
        {'name': 'Myclobutanil',    'type': 'Fungicide',           'dosage': '1 ml/L',   'frequency': 'Every 14 days'},
    ],
    'Tomato_Septoria_leaf_spot': [
        {'name': 'Chlorothalonil',  'type': 'Fungicide',           'dosage': '2 ml/L',   'frequency': 'Every 7–10 days'},
        {'name': 'Mancozeb',        'type': 'Fungicide',           'dosage': '2.5 g/L',  'frequency': 'Every 10 days'},
    ],
    'Potato___Early_blight': [
        {'name': 'Azoxystrobin',    'type': 'Fungicide',           'dosage': '0.8 ml/L', 'frequency': 'Every 14 days'},
        {'name': 'Pyraclostrobin',  'type': 'Fungicide',           'dosage': '1 ml/L',   'frequency': 'Every 10 days'},
    ],
    'Potato___Late_blight': [
        {'name': 'Dimethomorph',    'type': 'Systemic Fungicide',  'dosage': '0.6 g/L',  'frequency': 'Every 7 days'},
        {'name': 'Famoxadone',      'type': 'Fungicide',           'dosage': '0.5 g/L',  'frequency': 'Every 5 days'},
    ],
    'Pepper__bell___Bacterial_spot': [
        {'name': 'Copper-based bactericide','type': 'Bactericide', 'dosage': '3 g/L',    'frequency': 'Every 7–10 days'},
        {'name': 'Streptomycin',    'type': 'Antibiotic',          'dosage': '1 g/L',    'frequency': 'Every 10 days'},
    ],
}

MANAGEMENT_DB = {
    'Tomato_Early_blight':    ['Remove infected leaves immediately','Improve air circulation around plants','Water at base to avoid wetting leaves','Apply fungicide preventatively'],
    'Tomato_Late_blight':     ['Destroy infected plants completely','Use resistant varieties next season','Apply systemic fungicides','Avoid overhead irrigation'],
    'Tomato_Bacterial_spot':  ['Remove infected plant material','Use drip irrigation to avoid leaf wetness','Apply copper-based sprays preventatively','Practice strict sanitation'],
    'Tomato_Leaf_Mold':       ['Improve greenhouse ventilation','Reduce watering frequency','Space plants for better airflow','Apply fungicides before symptoms appear'],
    'Tomato_Septoria_leaf_spot':['Remove lower infected leaves','Avoid working with wet plants','Apply protective fungicides','Practice crop rotation'],
    'Potato___Early_blight':  ['Remove infected foliage','Practice crop rotation','Use certified seed potatoes','Apply protective fungicides'],
    'Potato___Late_blight':   ['Destroy all infected plants','Harvest early if infection is severe','Store potatoes in cool, dry conditions','Use resistant varieties next season'],
    'Pepper__bell___Bacterial_spot':['Remove and destroy infected plants','Avoid working with plants when wet','Use drip irrigation','Practice 2–3 year crop rotation'],
}

PREVENTION_TIPS = [
    'Practice crop rotation (3–4 year cycle)',
    'Use certified disease-free seeds',
    'Maintain proper plant spacing',
    'Water early in the day',
    'Remove plant debris after harvest',
    'Use mulch to prevent soil splashing',
    'Monitor plants weekly for early signs',
    'Disinfect tools between uses',
    'Choose resistant varieties when available',
]

def _default_info(): return {'description':'Plant disease affecting crop health','symptoms':'Various symptoms based on disease type','conditions':'Dependent on environmental factors','impact':'Potential yield reduction if untreated'}
def _default_pesticide(): return [{'name':'General Fungicide','type':'Broad-spectrum','dosage':'As per manufacturer','frequency':'Weekly'}]
def _default_management(): return ['Monitor plants regularly','Maintain proper spacing','Use disease-resistant varieties','Practice crop rotation']

def get_disease_info(name):      return DISEASE_DB.get(name, _default_info())
def get_pesticides(name):        return PESTICIDE_DB.get(name, _default_pesticide())
def get_management(name):        return MANAGEMENT_DB.get(name, _default_management())
def get_weather():
    return {
        'temperature': f"{random.randint(20,35)} °C",
        'humidity':    f"{random.randint(40,95)} %",
        'rainfall':    f"{random.randint(0,15)} mm",
        'wind_speed':  f"{random.randint(5,25)} km/h",
        'condition':   random.choice(['Sunny','Partly Cloudy','Cloudy','Light Rain','Humid']),
        'forecast':    random.choice(['Favorable for disease spread','Unfavorable for disease spread']),
    }

def build_detailed_report(disease_name, confidence):
    return {
        'disease_name':          disease_name,
        'confidence':            float(confidence),
        'disease_info':          get_disease_info(disease_name),
        'recommended_pesticides':get_pesticides(disease_name),
        'weather_conditions':    get_weather(),
        'management_strategy':   get_management(disease_name),
        'prevention_tips':       PREVENTION_TIPS,
    }

# ── Model loading ─────────────────────────────────────────────────────────────

class CropDiseasePredictor:
    def __init__(self, model_path, classes_path):
        self.model = keras.models.load_model(model_path)
        self.class_names = np.load(classes_path, allow_pickle=True)
        self.img_size = self.model.input_shape[1:3]
        print(f"✓ Model loaded. Input shape: {self.img_size}")

    def predict(self, image_path):
        img = Image.open(image_path).convert('RGB')
        img = ImageOps.fit(img, self.img_size, Image.LANCZOS)
        arr = np.expand_dims(np.array(img) / 255.0, axis=0)
        preds = self.model.predict(arr, verbose=0)
        idx   = np.argmax(preds[0])
        top3  = np.argsort(preds[0])[-3:][::-1]
        return {
            'predicted_class': str(self.class_names[idx]),
            'confidence':      float(preds[0][idx]),
            'top_predictions': [(str(self.class_names[i]), float(preds[0][i])) for i in top3],
        }

model_loaded = False
predictor    = None
try:
    model_files = sorted([f for f in os.listdir('models') if f.endswith('.h5') and 'crop_disease' in f])
    if model_files:
        cls_files = [f for f in os.listdir('models') if f.endswith('.npy') and 'classes' in f]
        predictor    = CropDiseasePredictor(
            os.path.join('models', model_files[-1]),
            os.path.join('models', cls_files[0]) if cls_files else 'models/crop_disease_model_classes.npy'
        )
        model_loaded = True
except Exception as e:
    print(f"✗ Model load error: {e}")

# ── Helpers ───────────────────────────────────────────────────────────────────

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def save_upload(file):
    filename        = secure_filename(file.filename)
    unique_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}_{filename}"
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
    file.save(filepath)
    return filepath, unique_filename

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
@login_required
def dashboard():
    return render_template('dashboard.html', model_loaded=model_loaded)

@app.route('/single')
@login_required
def single_predict():
    return render_template('single_predict.html')

@app.route('/do-predict', methods=['POST'])
@login_required
def do_predict():
    if not model_loaded or predictor is None:
        return render_template('single_predict.html', error='Model not loaded. Please train the model first.')

    if 'file' not in request.files or request.files['file'].filename == '':
        return render_template('single_predict.html', error='No file selected.')

    file = request.files['file']
    if not allowed_file(file.filename):
        return render_template('single_predict.html', error='Invalid file type. Please upload a JPG, PNG, BMP, or GIF.')

    try:
        filepath, unique_filename = save_upload(file)
        result = predictor.predict(filepath)
        report = build_detailed_report(result['predicted_class'], result['confidence'])

        # Store in session for the result page
        session['last_result'] = {
            'result':          report,
            'image_url':       f'/static/uploads/{unique_filename}',
            'top_predictions': [{'class': c, 'confidence': f'{v:.2%}'} for c, v in result['top_predictions']],
        }
        return redirect(url_for('result'))

    except Exception as e:
        print(traceback.format_exc())
        return render_template('single_predict.html', error=f'Prediction failed: {e}')

@app.route('/result')
@login_required
def result():
    data = session.get('last_result')
    if not data:
        return redirect(url_for('single_predict'))
    return render_template('result.html',
        result=data['result'],
        image_url=data['image_url'],
        top_predictions=data['top_predictions'])

@app.route('/batch')
@login_required
def batch_predict():
    return render_template('batch_predict.html')

@app.route('/do-batch', methods=['POST'])
@login_required
def do_batch_predict():
    if not model_loaded or predictor is None:
        return render_template('batch_predict.html', error='Model not loaded. Please train the model first.')

    files = request.files.getlist('files')
    if not files or all(f.filename == '' for f in files):
        return render_template('batch_predict.html', error='No files selected.')

    results = []
    for file in files[:10]:
        if not file or file.filename == '' or not allowed_file(file.filename):
            continue
        try:
            filepath, unique_filename = save_upload(file)
            pred   = predictor.predict(filepath)
            report = build_detailed_report(pred['predicted_class'], pred['confidence'])
            results.append({
                'filename':       file.filename,
                'prediction':     pred['predicted_class'],
                'confidence':     f"{pred['confidence']:.2%}",
                'image_url':      f'/static/uploads/{unique_filename}',
                'detailed_report':report,
                'success':        True,
            })
        except Exception as e:
            results.append({'filename': file.filename, 'error': str(e), 'success': False})

    if not results:
        return render_template('batch_predict.html', error='No valid images were processed.')

    session['last_batch'] = results
    return redirect(url_for('batch_result'))

@app.route('/batch-result')
@login_required
def batch_result():
    results = session.get('last_batch')
    if not results:
        return redirect(url_for('batch_predict'))
    healthy = sum(1 for r in results if r.get('success') and 'healthy' in r.get('prediction','').lower())
    disease = sum(1 for r in results if r.get('success') and 'healthy' not in r.get('prediction','').lower())
    errors  = sum(1 for r in results if not r.get('success'))
    return render_template('batch_result.html', results=results,
        healthy_count=healthy, disease_count=disease, error_count=errors)

# ── Error handlers ────────────────────────────────────────────────────────────
@app.errorhandler(413)
def too_large(e):    return jsonify({'error': 'File too large. Maximum size is 16 MB.'}), 413
@app.errorhandler(500)
def internal(e):     return jsonify({'error': 'Internal server error.'}), 500
@app.errorhandler(404)
def not_found(e):    return jsonify({'error': 'Not found.'}), 404

if __name__ == '__main__':
    print("Starting Crop Disease Predictor…")
    print(f"Model loaded: {model_loaded}")
    app.run(debug=True, host='0.0.0.0', port=5000)
