"""
simple_app.py — mock version of crop_disease.py for testing without TensorFlow.
Uses a MockPredictor that returns random results but exercises all pages and routes.
"""

import os, uuid, random
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from werkzeug.utils import secure_filename
from PIL import Image

from auth import auth_bp, init_db, login_required

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.secret_key = 'crop-disease-secret-key'

init_db()
app.register_blueprint(auth_bp)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# ── Mock predictor ─────────────────────────────────────────────────────────────

CLASS_NAMES = [
    'Tomato_healthy', 'Tomato_Early_blight', 'Tomato_Late_blight',
    'Tomato_Bacterial_spot', 'Tomato_Leaf_Mold', 'Tomato_Septoria_leaf_spot',
    'Potato___healthy', 'Potato___Early_blight', 'Potato___Late_blight',
    'Pepper__bell___healthy', 'Pepper__bell___Bacterial_spot',
]

DISEASE_DB = {
    'Tomato_Early_blight':    {'description':'Fungal disease causing concentric rings on leaves','symptoms':'Brown spots with concentric rings, yellowing leaves','conditions':'Warm, humid weather (20–30 °C)','impact':'Reduced yield up to 50 %'},
    'Tomato_Late_blight':     {'description':'Devastating fungal disease affecting leaves and fruits','symptoms':'Water-soaked lesions, white mold, rapid plant death','conditions':'Cool, wet weather (10–24 °C)','impact':'Complete crop loss possible'},
    'Tomato_healthy':         {'description':'Healthy plant with no disease symptoms','symptoms':'Vibrant green leaves, strong stem, normal growth','conditions':'Ideal growing conditions','impact':'Optimal yield and quality'},
    'Tomato_Bacterial_spot':  {'description':'Bacterial infection causing leaf spots','symptoms':'Small water-soaked spots, leaf yellowing','conditions':'Warm, humid conditions with rain','impact':'Reduced yield and fruit quality'},
    'Tomato_Leaf_Mold':       {'description':'Fungal disease affecting tomato leaves','symptoms':'Yellow spots on upper leaves, gray mold underneath','conditions':'High humidity, poor air circulation','impact':'Reduced photosynthesis and yield'},
    'Tomato_Septoria_leaf_spot':{'description':'Fungal disease causing circular spots','symptoms':'Circular spots with dark borders, yellowing leaves','conditions':'Warm, humid weather','impact':'Reduced photosynthesis and yield'},
    'Potato___Early_blight':  {'description':'Common fungal disease in potato crops','symptoms':'Dark spots with target pattern, yellow leaves','conditions':'Warm temperatures, wet/dry cycles','impact':'Reduced tuber size and quantity'},
    'Potato___Late_blight':   {'description':'Serious disease that caused the Irish Potato Famine','symptoms':'Water-soaked lesions, rapid spreading, foul odor','conditions':'Cool, moist weather (7–21 °C)','impact':'Complete destruction of crop possible'},
    'Potato___healthy':       {'description':'Healthy potato plant','symptoms':'Green foliage, normal growth, healthy tubers','conditions':'Optimal growing environment','impact':'Good yield and quality'},
    'Pepper__bell___Bacterial_spot':{'description':'Bacterial disease affecting pepper plants','symptoms':'Small water-soaked spots, leaf yellowing','conditions':'Warm, wet weather','impact':'Reduced fruit quality'},
    'Pepper__bell___healthy': {'description':'Healthy pepper plant','symptoms':'Green foliage, normal growth, healthy fruits','conditions':'Optimal growing environment','impact':'Good yield and quality'},
}
PESTICIDE_DB = {
    'Tomato_Early_blight':    [{'name':'Chlorothalonil','type':'Fungicide','dosage':'2 ml/L','frequency':'Every 7–10 days'}],
    'Tomato_Late_blight':     [{'name':'Metalaxyl','type':'Systemic Fungicide','dosage':'1.5 g/L','frequency':'Every 5–7 days'},{'name':'Copper hydroxide','type':'Protective Fungicide','dosage':'3 g/L','frequency':'Weekly'}],
    'Tomato_Bacterial_spot':  [{'name':'Copper hydroxide','type':'Bactericide','dosage':'3 g/L','frequency':'Every 7 days'},{'name':'Bacillus subtilis','type':'Biological control','dosage':'5 g/L','frequency':'Every 10 days'}],
    'Tomato_Leaf_Mold':       [{'name':'Chlorothalonil','type':'Fungicide','dosage':'2 ml/L','frequency':'Every 7–10 days'}],
    'Tomato_Septoria_leaf_spot':[{'name':'Mancozeb','type':'Fungicide','dosage':'2.5 g/L','frequency':'Every 10 days'}],
    'Potato___Early_blight':  [{'name':'Azoxystrobin','type':'Fungicide','dosage':'0.8 ml/L','frequency':'Every 14 days'}],
    'Potato___Late_blight':   [{'name':'Dimethomorph','type':'Systemic Fungicide','dosage':'0.6 g/L','frequency':'Every 7 days'}],
    'Pepper__bell___Bacterial_spot':[{'name':'Copper-based bactericide','type':'Bactericide','dosage':'3 g/L','frequency':'Every 7–10 days'}],
}
MANAGEMENT_DB = {
    'Tomato_Early_blight':   ['Remove infected leaves immediately','Improve air circulation','Water at base','Apply fungicide preventatively'],
    'Tomato_Late_blight':    ['Destroy infected plants completely','Use resistant varieties','Apply systemic fungicides','Avoid overhead irrigation'],
    'Tomato_Bacterial_spot': ['Remove infected plant material','Use drip irrigation','Apply copper-based sprays','Practice strict sanitation'],
    'Potato___Early_blight': ['Remove infected foliage','Practice crop rotation','Use certified seed potatoes','Apply protective fungicides'],
    'Potato___Late_blight':  ['Destroy all infected plants','Harvest early if severe','Store in cool dry conditions','Use resistant varieties'],
    'Pepper__bell___Bacterial_spot':['Remove infected plants','Avoid working when wet','Use drip irrigation','Practice crop rotation'],
}
HEALTHY_MANAGEMENT = ['Maintain current practices','Monitor regularly for early signs','Ensure proper nutrition','Continue preventive measures']
PREVENTION_TIPS = ['Practice crop rotation (3–4 year cycle)','Use certified disease-free seeds','Maintain proper plant spacing','Water early in the day','Remove plant debris after harvest','Monitor plants weekly','Disinfect tools between uses','Choose resistant varieties when available']

def _fake_weather():
    return {'temperature':f"{random.randint(20,35)} °C",'humidity':f"{random.randint(40,95)} %",'rainfall':f"{random.randint(0,15)} mm",'wind_speed':f"{random.randint(5,25)} km/h",'condition':random.choice(['Sunny','Partly Cloudy','Cloudy','Light Rain','Humid']),'forecast':random.choice(['Favorable for disease spread','Unfavorable for disease spread'])}

def fake_predict(filepath):
    predicted = random.choice(CLASS_NAMES)
    conf = random.uniform(0.70, 0.97)
    others = [c for c in CLASS_NAMES if c != predicted]
    random.shuffle(others)
    top3 = [(predicted, conf)] + [(others[i], random.uniform(0.01, 0.15)) for i in range(2)]
    return {'predicted_class': predicted, 'confidence': conf, 'top_predictions': top3}

def build_report(disease_name, confidence):
    is_healthy = 'healthy' in disease_name.lower()
    return {
        'disease_name':          disease_name,
        'confidence':            float(confidence),
        'disease_info':          DISEASE_DB.get(disease_name, {'description':'Unknown disease','symptoms':'—','conditions':'—','impact':'—'}),
        'recommended_pesticides':[] if is_healthy else PESTICIDE_DB.get(disease_name, [{'name':'General Fungicide','type':'Broad-spectrum','dosage':'As per label','frequency':'Weekly'}]),
        'weather_conditions':    _fake_weather(),
        'management_strategy':   HEALTHY_MANAGEMENT if is_healthy else MANAGEMENT_DB.get(disease_name, ['Monitor plants regularly','Maintain proper spacing']),
        'prevention_tips':       PREVENTION_TIPS,
    }

# ── Helpers ────────────────────────────────────────────────────────────────────

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def save_upload(file):
    filename = secure_filename(file.filename)
    unique   = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}_{filename}"
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    path = os.path.join(app.config['UPLOAD_FOLDER'], unique)
    file.save(path)
    return path, unique

# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route('/')
@login_required
def dashboard():
    return render_template('dashboard.html', model_loaded=True)

@app.route('/single')
@login_required
def single_predict():
    return render_template('single_predict.html')

@app.route('/do-predict', methods=['POST'])
@login_required
def do_predict():
    if 'file' not in request.files or request.files['file'].filename == '':
        return render_template('single_predict.html', error='No file selected.')
    file = request.files['file']
    if not allowed_file(file.filename):
        return render_template('single_predict.html', error='Invalid file type.')
    try:
        filepath, unique = save_upload(file)
        pred   = fake_predict(filepath)
        report = build_report(pred['predicted_class'], pred['confidence'])
        session['last_result'] = {
            'result':          report,
            'image_url':       f'/static/uploads/{unique}',
            'top_predictions': [{'class': c, 'confidence': f'{v:.2%}'} for c, v in pred['top_predictions']],
        }
        return redirect(url_for('result'))
    except Exception as e:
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
    files = request.files.getlist('files')
    if not files or all(f.filename == '' for f in files):
        return render_template('batch_predict.html', error='No files selected.')
    results = []
    for file in files[:10]:
        if not file or file.filename == '' or not allowed_file(file.filename):
            continue
        try:
            filepath, unique = save_upload(file)
            pred   = fake_predict(filepath)
            report = build_report(pred['predicted_class'], pred['confidence'])
            results.append({
                'filename':       file.filename,
                'prediction':     pred['predicted_class'],
                'confidence':     f"{pred['confidence']:.2%}",
                'image_url':      f'/static/uploads/{unique}',
                'detailed_report':report,
                'success':        True,
            })
        except Exception as e:
            results.append({'filename': file.filename, 'error': str(e), 'success': False})
    if not results:
        return render_template('batch_predict.html', error='No valid images processed.')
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

@app.errorhandler(413)
def too_large(e): return jsonify({'error': 'File too large. Max 16 MB.'}), 413

if __name__ == '__main__':
    print("Starting simple test app…")
    app.run(debug=True, host='0.0.0.0', port=5000)
