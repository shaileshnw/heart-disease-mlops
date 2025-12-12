from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
import logging
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
import time
import os

# Initialize Flask app
app = Flask(__name__)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Prometheus metrics
REQUEST_COUNT = Counter('http_requests_total', 'Total HTTP Requests', ['method', 'endpoint', 'status'])
REQUEST_LATENCY = Histogram('http_request_duration_seconds', 'HTTP request latency', ['endpoint'])

# Load model and preprocessor
MODEL_PATH = os.getenv('MODEL_PATH', 'models/best_model.pkl')
PREPROCESSOR_PATH = os.getenv('PREPROCESSOR_PATH', 'models/preprocessor.pkl')

try:
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    logger.info("Model and preprocessor loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {str(e)}")
    raise

# Expected features
EXPECTED_FEATURES = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 
                     'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

def validate_input(data):
    """Validate input data"""
    if not isinstance(data, dict):
        return False, "Input must be a JSON object"
    
    missing_features = [f for f in EXPECTED_FEATURES if f not in data]
    if missing_features:
        return False, f"Missing features: {missing_features}"
    
    return True, "Valid"

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

@app.route('/metrics', methods=['GET'])
def metrics():
    """Prometheus metrics endpoint"""
    return generate_latest(), 200, {'Content-Type': CONTENT_TYPE_LATEST}

@app.route('/predict', methods=['POST'])
@REQUEST_LATENCY.labels('predict').time()
def predict():
    """Prediction endpoint"""
    start_time = time.time()
    
    try:
        # Get JSON data
        data = request.get_json()
        
        # Validate input
        is_valid, message = validate_input(data)
        if not is_valid:
            REQUEST_COUNT.labels('POST', 'predict', '400').inc()
            return jsonify({'error': message}), 400
        
        # Convert to DataFrame
        input_df = pd.DataFrame([data])
        
        # Preprocess
        processed_data = preprocessor.transform(input_df)
        
        # Make prediction
        prediction = model.predict(processed_data)[0]
        probability = model.predict_proba(processed_data)[0][1]
        
        # Log prediction
        logger.info(f"Prediction made: {prediction}, Probability: {probability:.3f}")
        
        # Calculate latency
        latency = time.time() - start_time
        
        # Increment success counter
        REQUEST_COUNT.labels('POST', 'predict', '200').inc()
        
        # Return response
        return jsonify({
            'prediction': int(prediction),
            'probability': float(probability),
            'message': 'Heart disease detected' if prediction == 1 else 'No heart disease detected',
            'latency_seconds': latency
        })
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        REQUEST_COUNT.labels('POST', 'predict', '500').inc()
        return jsonify({'error': str(e)}), 500

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """Batch prediction endpoint"""
    try:
        data = request.get_json()
        
        if not isinstance(data, list):
            return jsonify({'error': 'Input must be a list of records'}), 400
        
        # Process each record
        results = []
        for record in data:
            input_df = pd.DataFrame([record])
            processed_data = preprocessor.transform(input_df)
            prediction = model.predict(processed_data)[0]
            probability = model.predict_proba(processed_data)[0][1]
            
            results.append({
                'prediction': int(prediction),
                'probability': float(probability)
            })
        
        return jsonify({'predictions': results})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=False)