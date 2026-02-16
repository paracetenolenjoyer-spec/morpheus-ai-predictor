"""
MORPHEUS v1.0 - Web Application
================================
Flask backend for the web interface
"""

from flask import Flask, render_template, request, jsonify, send_file
import numpy as np
import pandas as pd
import pickle
import os
from werkzeug.utils import secure_filename
import json
from datetime import datetime

# Import Morpheus
import sys
sys.path.append('.')
from morpheus_v1 import MorpheusPredictor, MorpheusAPI

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Global predictor
predictor = None
api = None
is_trained = False
feature_names = []

# Create necessary directories
os.makedirs('uploads', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('outputs', exist_ok=True)


@app.route('/')
def index():
    """Home page"""
    return render_template('index.html', is_trained=is_trained)


@app.route('/api/train', methods=['POST'])
def train_model():
    """Train Morpheus from uploaded CSV"""
    global predictor, api, is_trained, feature_names
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    target_column = request.form.get('target_column')
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not target_column:
        return jsonify({'error': 'Target column not specified'}), 400
    
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Load data
        df = pd.read_csv(filepath)
        
        # Check if target column exists
        if target_column not in df.columns:
            return jsonify({
                'error': f'Target column "{target_column}" not found. Available columns: {", ".join(df.columns)}'
            }), 400
        
        # Initialize and train Morpheus
        predictor = MorpheusPredictor(
            use_advanced_features=True,
            optimize_hyperparameters=False
        )
        
        X_train, X_test, y_train, y_test = predictor.prepare_data(df, target_column)
        training_history = predictor.train(X_train, y_train)
        results = predictor.evaluate(X_test, y_test)
        
        # Create API
        api = MorpheusAPI(predictor)
        feature_names = predictor.original_feature_names
        is_trained = True
        
        # Save model
        model_path = os.path.join('models', 'morpheus_model.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump({'predictor': predictor, 'api': api, 'features': feature_names}, f)
        
        # Get best model stats
        best_model = max(results.items(), key=lambda x: x[1]['r2'])
        
        return jsonify({
            'success': True,
            'message': 'Model trained successfully!',
            'features': feature_names,
            'n_samples': len(df),
            'best_model': best_model[0],
            'r2_score': best_model[1]['r2'],
            'rmse': best_model[1]['rmse'],
            'mape': best_model[1]['mape']
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict', methods=['POST'])
def predict():
    """Make a single prediction"""
    global api, is_trained, feature_names
    
    if not is_trained or api is None:
        return jsonify({'error': 'Model not trained yet. Please train a model first.'}), 400
    
    try:
        # Get input data
        input_data = request.json
        
        # Validate input
        for feature in feature_names:
            if feature not in input_data:
                return jsonify({'error': f'Missing feature: {feature}'}), 400
        
        # Make prediction
        result = api.predict_single(input_data)
        
        return jsonify({
            'success': True,
            'prediction': float(result['prediction']),
            'confidence_interval': [
                float(result['confidence_interval_95'][0]),
                float(result['confidence_interval_95'][1])
            ],
            'uncertainty': float(result['uncertainty']),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/batch_predict', methods=['POST'])
def batch_predict():
    """Batch predictions from CSV"""
    global api, is_trained, feature_names
    
    if not is_trained or api is None:
        return jsonify({'error': 'Model not trained yet'}), 400
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    try:
        # Save and read file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        df = pd.read_csv(filepath)
        
        # Make predictions
        results_df = api.predict_batch(df)
        
        # Save results
        output_filename = f'predictions_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        output_path = os.path.join('outputs', output_filename)
        results_df.to_csv(output_path, index=False)
        
        return jsonify({
            'success': True,
            'n_predictions': len(results_df),
            'download_url': f'/api/download/{output_filename}',
            'summary': {
                'mean': float(results_df['prediction'].mean()),
                'min': float(results_df['prediction'].min()),
                'max': float(results_df['prediction'].max()),
                'avg_uncertainty': float(results_df['uncertainty'].mean())
            }
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/download/<filename>')
def download_file(filename):
    """Download prediction results"""
    filepath = os.path.join('outputs', filename)
    if os.path.exists(filepath):
        return send_file(filepath, as_attachment=True)
    else:
        return jsonify({'error': 'File not found'}), 404


@app.route('/api/features')
def get_features():
    """Get list of required features"""
    global is_trained, feature_names
    
    if not is_trained:
        return jsonify({'error': 'Model not trained yet'}), 400
    
    return jsonify({
        'features': feature_names,
        'is_trained': is_trained
    })


@app.route('/api/load_model', methods=['POST'])
def load_model():
    """Load a previously trained model"""
    global predictor, api, is_trained, feature_names
    
    model_path = os.path.join('models', 'morpheus_model.pkl')
    
    if not os.path.exists(model_path):
        return jsonify({'error': 'No saved model found'}), 404
    
    try:
        with open(model_path, 'rb') as f:
            saved_data = pickle.load(f)
        
        predictor = saved_data['predictor']
        api = saved_data['api']
        feature_names = saved_data['features']
        is_trained = True
        
        return jsonify({
            'success': True,
            'message': 'Model loaded successfully',
            'features': feature_names
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/status')
def status():
    """Get system status"""
    return jsonify({
        'is_trained': is_trained,
        'features': feature_names if is_trained else [],
        'version': '1.0.0'
    })


if __name__ == '__main__':
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║                           MORPHEUS v1.0                                      ║
║                         Web Application Server                               ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝

Starting server...
Access the web app at: http://localhost:5000

    """)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
