"""
Simple Flask API for Skin Allergy Risk Prediction
Provides REST endpoints for making predictions
"""

from flask import Flask, request, jsonify, render_template_string
import pandas as pd
import numpy as np
import logging
from datetime import datetime
import os
import json

import config
from data_preprocessing import DataPreprocessor
from model import XGBoostSkinAllergyModel

# Set up logging
logging.basicConfig(level=getattr(logging, config.LOG_LEVEL),
                   format=config.LOG_FORMAT)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)

# Global variables for model and preprocessor
model = None
preprocessor = None

def load_model_and_preprocessor():
    """Load trained model and preprocessor"""
    global model, preprocessor
    
    try:
        model = XGBoostSkinAllergyModel()
        model.load_model()
        
        preprocessor = DataPreprocessor()
        preprocessor.load_preprocessor()
        
        logger.info("Model and preprocessor loaded successfully!")
        return True
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        return False

# HTML template for the web interface
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Skin Allergy Risk Prediction</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .container {
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        h1 {
            color: #2c3e50;
            text-align: center;
            margin-bottom: 30px;
        }
        .form-group {
            margin-bottom: 15px;
        }
        label {
            display: block;
            margin-bottom: 5px;
            font-weight: bold;
            color: #34495e;
        }
        input, select {
            width: 100%;
            padding: 10px;
            border: 2px solid #bdc3c7;
            border-radius: 5px;
            font-size: 14px;
        }
        input:focus, select:focus {
            border-color: #3498db;
            outline: none;
        }
        .btn {
            background-color: #3498db;
            color: white;
            padding: 12px 30px;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-size: 16px;
            width: 100%;
            margin-top: 20px;
        }
        .btn:hover {
            background-color: #2980b9;
        }
        .result {
            margin-top: 20px;
            padding: 20px;
            border-radius: 5px;
            display: none;
        }
        .result.low { background-color: #d5fcd5; border-left: 5px solid #27ae60; }
        .result.medium { background-color: #fff3cd; border-left: 5px solid #f39c12; }
        .result.high { background-color: #f8d7da; border-left: 5px solid #e74c3c; }
        .form-row {
            display: flex;
            gap: 15px;
        }
        .form-row .form-group {
            flex: 1;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🧴 Skin Allergy Risk Prediction</h1>
        
        <form id="predictionForm">
            <div class="form-row">
                <div class="form-group">
                    <label for="age">Age:</label>
                    <input type="number" id="age" name="age" min="1" max="120" required>
                </div>
                <div class="form-group">
                    <label for="gender">Gender:</label>
                    <select id="gender" name="gender" required>
                        <option value="">Select Gender</option>
                        <option value="Male">Male</option>
                        <option value="Female">Female</option>
                    </select>
                </div>
            </div>
            
            <div class="form-row">
                <div class="form-group">
                    <label for="skin_type">Skin Type:</label>
                    <select id="skin_type" name="skin_type" required>
                        <option value="">Select Skin Type</option>
                        <option value="Type_I">Type I (Very Fair)</option>
                        <option value="Type_II">Type II (Fair)</option>
                        <option value="Type_III">Type III (Medium)</option>
                        <option value="Type_IV">Type IV (Olive)</option>
                        <option value="Type_V">Type V (Brown)</option>
                        <option value="Type_VI">Type VI (Dark Brown/Black)</option>
                    </select>
                </div>
                <div class="form-group">
                    <label for="occupation">Occupation:</label>
                    <select id="occupation" name="occupation" required>
                        <option value="">Select Occupation</option>
                        <option value="healthcare">Healthcare</option>
                        <option value="beauty_cosmetics">Beauty/Cosmetics</option>
                        <option value="cleaning_services">Cleaning Services</option>
                        <option value="manufacturing">Manufacturing</option>
                        <option value="food_service">Food Service</option>
                        <option value="office_work">Office Work</option>
                        <option value="education">Education</option>
                        <option value="other">Other</option>
                    </select>
                </div>
            </div>
            
            <div class="form-row">
                <div class="form-group">
                    <label for="season">Current Season:</label>
                    <select id="season" name="season" required>
                        <option value="">Select Season</option>
                        <option value="Spring">Spring</option>
                        <option value="Summer">Summer</option>
                        <option value="Fall">Fall</option>
                        <option value="Winter">Winter</option>
                    </select>
                </div>
                <div class="form-group">
                    <label for="known_primary_allergen">Known Primary Allergen:</label>
                    <select id="known_primary_allergen" name="known_primary_allergen" required>
                        <option value="">Select Primary Allergen</option>
                        <option value="none">None Known</option>
                        <option value="nickel">Nickel</option>
                        <option value="fragrance">Fragrance</option>
                        <option value="latex">Latex</option>
                        <option value="preservatives">Preservatives</option>
                        <option value="dyes">Dyes</option>
                        <option value="formaldehyde">Formaldehyde</option>
                    </select>
                </div>
            </div>
            
            <div class="form-row">
                <div class="form-group">
                    <label for="stress_level">Stress Level (1-10):</label>
                    <input type="range" id="stress_level" name="stress_level" min="1" max="10" value="5" 
                           oninput="this.nextElementSibling.value = this.value">
                    <output>5</output>
                </div>
                <div class="form-group">
                    <label for="sleep_quality_score">Sleep Quality (1-10):</label>
                    <input type="range" id="sleep_quality_score" name="sleep_quality_score" min="1" max="10" value="7"
                           oninput="this.nextElementSibling.value = this.value">
                    <output>7</output>
                </div>
            </div>
            
            <div class="form-row">
                <div class="form-group">
                    <label for="cosmetic_usage_frequency">Cosmetic Usage (0-10):</label>
                    <input type="range" id="cosmetic_usage_frequency" name="cosmetic_usage_frequency" min="0" max="10" value="3"
                           oninput="this.nextElementSibling.value = this.value">
                    <output>3</output>
                </div>
                <div class="form-group">
                    <label for="exercise_frequency_per_week">Exercise Days/Week:</label>
                    <input type="number" id="exercise_frequency_per_week" name="exercise_frequency_per_week" 
                           min="0" max="7" value="3" required>
                </div>
            </div>
            
            <div class="form-row">
                <div class="form-group">
                    <label for="family_history_allergies">Family History of Allergies:</label>
                    <select id="family_history_allergies" name="family_history_allergies" required>
                        <option value="">Select</option>
                        <option value="0">No</option>
                        <option value="1">Yes</option>
                    </select>
                </div>
                <div class="form-group">
                    <label for="previous_allergic_reactions">Previous Allergic Reactions:</label>
                    <select id="previous_allergic_reactions" name="previous_allergic_reactions" required>
                        <option value="">Select</option>
                        <option value="0">No</option>
                        <option value="1">Yes</option>
                    </select>
                </div>
            </div>
            
            <button type="submit" class="btn">Predict Allergy Risk</button>
        </form>
        
        <div id="result" class="result">
            <h3 id="resultTitle"></h3>
            <p id="resultText"></p>
            <p id="confidenceText"></p>
        </div>
    </div>
    
    <script>
        document.getElementById('predictionForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            
            const formData = new FormData(this);
            const data = Object.fromEntries(formData.entries());
            
            // Convert numeric fields
            const numericFields = ['age', 'stress_level', 'sleep_quality_score', 
                                 'cosmetic_usage_frequency', 'exercise_frequency_per_week',
                                 'family_history_allergies', 'previous_allergic_reactions'];
            
            numericFields.forEach(field => {
                if (data[field] !== undefined) {
                    data[field] = parseFloat(data[field]);
                }
            });
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(data)
                });
                
                const result = await response.json();
                
                if (result.error) {
                    alert('Error: ' + result.error);
                    return;
                }
                
                // Display result
                const resultDiv = document.getElementById('result');
                const resultTitle = document.getElementById('resultTitle');
                const resultText = document.getElementById('resultText');
                const confidenceText = document.getElementById('confidenceText');
                
                resultTitle.textContent = `Risk Level: ${result.risk_level}`;
                resultText.textContent = result.interpretation;
                confidenceText.textContent = `Confidence: ${(result.confidence * 100).toFixed(1)}%`;
                
                // Set color based on risk level
                resultDiv.className = 'result ' + result.risk_level.toLowerCase();
                resultDiv.style.display = 'block';
                
                // Scroll to result
                resultDiv.scrollIntoView({ behavior: 'smooth' });
                
            } catch (error) {
                alert('Error making prediction: ' + error.message);
            }
        });
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    """Serve the web interface"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/health')
def health_check():
    """Health check endpoint"""
    status = {
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': model is not None,
        'preprocessor_loaded': preprocessor is not None
    }
    return jsonify(status)

@app.route('/predict', methods=['POST'])
def predict():
    """Make allergy risk prediction"""
    try:
        # Check if model is loaded
        if model is None or preprocessor is None:
            logger.error("Model or preprocessor not loaded")
            return jsonify({'error': 'Model not loaded. Please ensure the trained model files exist.'}), 500
        
        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            logger.error("No data provided in request")
            return jsonify({'error': 'No data provided'}), 400
        
        logger.info(f"Received prediction request with data: {data}")
        
        # Create DataFrame with default values for missing features
        input_data = create_input_dataframe(data)
        logger.info(f"Created input dataframe with shape: {input_data.shape}")
        
        # Make prediction
        prediction_results = make_prediction(input_data)
        logger.info("Prediction completed successfully")
        
        return jsonify(prediction_results)
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        logger.error(f"Error type: {type(e).__name__}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

def create_input_dataframe(data):
    """Create a DataFrame with all required features"""
    # Default values for features not provided in the web form
    default_values = {
        'age': 30,
        'gender': 'Female',
        'skin_type': 'Type_III',
        'occupation': 'office_work',
        'family_history_allergies': 0,
        'previous_allergic_reactions': 0,
        'asthma': 0,
        'eczema': 0,
        'autoimmune_conditions': 0,
        'known_primary_allergen': 'none',
        'season': 'Summer',
        'pollen_count': 50.0,
        'humidity_percent': 60.0,
        'temperature_celsius': 22.0,
        'air_quality_index': 80.0,
        'uv_index': 6.0,
        'stress_level': 5,
        'sleep_quality_score': 7,
        'exercise_frequency_per_week': 3,
        'diet_type': 'Omnivore',
        'smoking_status': 'Never',
        'alcohol_consumption_per_week': 2,
        'cosmetic_usage_frequency': 3,
        'skincare_routine_frequency': 3,
        'hair_product_usage': 2,
        'fragrance_usage_frequency': 2,
        'household_chemical_exposure': 5,
        'occupational_chemical_exposure': 3,
        'new_products_tried_recently': 0
    }
    
    # Update defaults with provided data
    for key, value in data.items():
        if key in default_values:
            default_values[key] = value
    
    # Create DataFrame
    df = pd.DataFrame([default_values])
    
    return df

def make_prediction(input_data):
    """Make prediction and return formatted results"""
    try:
        # Check if the new method exists, otherwise use workaround
        if hasattr(preprocessor, 'transform_for_prediction'):
            # Use the new method if available
            X_processed = preprocessor.transform_for_prediction(input_data)
        else:
            # Workaround for older preprocessor: add dummy target column
            input_data_copy = input_data.copy()
            input_data_copy[config.TARGET_COLUMN] = 'Low'  # Dummy value
            X_processed = preprocessor.transform(input_data_copy)
        
        # Make prediction
        prediction = model.predict(X_processed)
        probabilities = model.predict_proba(X_processed)
        
        # Convert prediction back to label
        risk_level = preprocessor.target_encoder.inverse_transform(prediction)[0]
        confidence = float(np.max(probabilities[0]))  # Ensure float conversion
        
        # Get probability for each class
        class_probabilities = {}
        for i, class_name in enumerate(preprocessor.target_encoder.classes_):
            # Ensure float conversion for NumPy 2.0 compatibility
            prob_value = float(probabilities[0][i])
            class_probabilities[class_name] = prob_value
        
        # Generate interpretation
        interpretation = generate_interpretation(risk_level, confidence, class_probabilities)
        
        # Create recommendations
        recommendations = generate_recommendations(risk_level, input_data.iloc[0])
        
        result = {
            'risk_level': str(risk_level),  # Ensure string conversion
            'confidence': confidence,
            'probabilities': class_probabilities,
            'interpretation': interpretation,
            'recommendations': recommendations,
            'timestamp': datetime.now().isoformat()
        }
        
        return result
        
    except Exception as e:
        logger.error(f"Prediction processing error: {str(e)}")
        logger.error(f"Error details: {repr(e)}")
        raise

def generate_interpretation(risk_level, confidence, probabilities):
    """Generate human-readable interpretation"""
    interpretations = {
        'Low': f"Based on the provided information, you have a LOW risk of developing skin allergies. "
               f"This suggests that your current lifestyle and environmental factors are favorable for skin health.",
        
        'Medium': f"Based on the provided information, you have a MEDIUM risk of developing skin allergies. "
                  f"While not immediately concerning, you should be mindful of potential triggers and "
                  f"consider preventive measures.",
        
        'High': f"Based on the provided information, you have a HIGH risk of developing skin allergies. "
                f"It's recommended to consult with a dermatologist and take preventive measures to "
                f"reduce exposure to potential allergens."
    }
    
    base_interpretation = interpretations.get(risk_level, "Unable to determine risk level.")
    
    if confidence < 0.6:
        base_interpretation += f" Please note that this prediction has moderate confidence ({confidence*100:.1f}%). " \
                              f"Consider providing more detailed information for a more accurate assessment."
    
    return base_interpretation

def generate_recommendations(risk_level, user_data):
    """Generate personalized recommendations"""
    recommendations = []
    
    if risk_level == 'High':
        recommendations.extend([
            "Consult with a dermatologist for professional assessment",
            "Consider patch testing to identify specific allergens",
            "Use hypoallergenic skincare products"
        ])
    
    if risk_level in ['Medium', 'High']:
        recommendations.extend([
            "Read product labels carefully and avoid known irritants",
            "Perform patch tests before trying new cosmetic products",
            "Maintain a skincare diary to track potential triggers"
        ])
    
    # Stress-based recommendations
    if user_data.get('stress_level', 5) > 7:
        recommendations.append("Consider stress management techniques as stress can trigger skin reactions")
    
    # Sleep-based recommendations
    if user_data.get('sleep_quality_score', 7) < 5:
        recommendations.append("Improve sleep quality as poor sleep can affect skin health")
    
    # Product usage recommendations
    if user_data.get('cosmetic_usage_frequency', 3) > 7:
        recommendations.append("Consider reducing cosmetic usage frequency and opt for minimal, hypoallergenic products")
    
    # Seasonal recommendations
    if user_data.get('season') == 'Spring':
        recommendations.append("Take extra precautions during spring due to increased pollen levels")
    
    # General recommendations
    recommendations.extend([
        "Maintain good skin hygiene with gentle, fragrance-free products",
        "Stay hydrated and maintain a healthy diet",
        "Protect your skin from excessive sun exposure"
    ])
    
    return recommendations[:8]  # Limit to 8 recommendations

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Make predictions for multiple samples"""
    try:
        # Check if model is loaded
        if model is None or preprocessor is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        # Get JSON data
        data = request.get_json()
        
        if not data or 'samples' not in data:
            return jsonify({'error': 'No samples provided'}), 400
        
        samples = data['samples']
        results = []
        
        for sample in samples:
            input_data = create_input_dataframe(sample)
            prediction_result = make_prediction(input_data)
            results.append(prediction_result)
        
        return jsonify({
            'predictions': results,
            'total_samples': len(results),
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        return jsonify({'error': f'Batch prediction failed: {str(e)}'}), 500

@app.route('/model_info')
def model_info():
    """Get information about the loaded model"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    info = model.get_model_info()
    info['feature_importance'] = model.get_feature_importance('gain', 10)
    
    return jsonify(info)

# Initialize the application
def initialize_app():
    """Initialize the Flask application"""
    logger.info("Initializing Skin Allergy Prediction API...")
    
    # Load model and preprocessor
    if load_model_and_preprocessor():
        logger.info("API initialization completed successfully!")
        return True
    else:
        logger.error("Failed to initialize API - model loading failed")
        return False

if __name__ == '__main__':
    # Initialize the app
    if initialize_app():
        logger.info(f"Starting API server on {config.API_HOST}:{config.API_PORT}")
        app.run(
            host=config.API_HOST,
            port=config.API_PORT,
            debug=config.API_DEBUG
        )
    else:
        logger.error("Cannot start API - initialization failed")
        exit(1)
