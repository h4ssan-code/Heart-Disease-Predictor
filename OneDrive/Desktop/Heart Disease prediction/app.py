from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

app = Flask(__name__)

# Global variables for model and scaler
model = None
scaler = None

def create_sample_data():
    """Create sample heart disease data for training"""
    np.random.seed(42)
    n_samples = 1000
    
    # Generate synthetic heart disease data
    data = {
        'age': np.random.randint(29, 80, n_samples),
        'sex': np.random.randint(0, 2, n_samples),  # 0: female, 1: male
        'cp': np.random.randint(0, 4, n_samples),   # chest pain type
        'trestbps': np.random.randint(94, 200, n_samples),  # resting blood pressure
        'chol': np.random.randint(126, 564, n_samples),     # cholesterol
        'fbs': np.random.randint(0, 2, n_samples),          # fasting blood sugar
        'restecg': np.random.randint(0, 3, n_samples),      # resting ECG
        'thalach': np.random.randint(71, 202, n_samples),   # max heart rate
        'exang': np.random.randint(0, 2, n_samples),        # exercise induced angina
        'oldpeak': np.random.uniform(0, 6.2, n_samples),    # ST depression
        'slope': np.random.randint(0, 3, n_samples),        # slope of peak exercise
        'ca': np.random.randint(0, 4, n_samples),           # number of major vessels
        'thal': np.random.randint(0, 3, n_samples),         # thalassemia
        'target': np.random.randint(0, 2, n_samples)        # heart disease (0: no, 1: yes)
    }
    
    return pd.DataFrame(data)

def train_model():
    """Train the heart disease prediction model"""
    global model, scaler
    
    # Create or load sample data
    if not os.path.exists('heart_disease_data.csv'):
        df = create_sample_data()
        df.to_csv('heart_disease_data.csv', index=False)
    else:
        df = pd.read_csv('heart_disease_data.csv')
    
    # Prepare features and target
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train the model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate the model
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    # Save the model and scaler
    joblib.dump(model, 'heart_disease_model.pkl')
    joblib.dump(scaler, 'heart_disease_scaler.pkl')
    
    print(f"Model trained with accuracy: {accuracy:.2f}")
    return accuracy

def load_model():
    """Load the trained model and scaler"""
    global model, scaler
    
    if os.path.exists('heart_disease_model.pkl') and os.path.exists('heart_disease_scaler.pkl'):
        model = joblib.load('heart_disease_model.pkl')
        scaler = joblib.load('heart_disease_scaler.pkl')
        print("Model loaded successfully")
    else:
        print("Model not found, training new model...")
        train_model()

@app.route('/')
def index():
    """Main page with the prediction form"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    try:
        # Get form data
        data = request.get_json()
        
        # Extract features
        features = [
            int(data['age']),
            int(data['sex']),
            int(data['cp']),
            int(data['trestbps']),
            int(data['chol']),
            int(data['fbs']),
            int(data['restecg']),
            int(data['thalach']),
            int(data['exang']),
            float(data['oldpeak']),
            int(data['slope']),
            int(data['ca']),
            int(data['thal'])
        ]
        
        # Convert to numpy array and reshape
        features_array = np.array(features).reshape(1, -1)
        
        # Scale the features
        features_scaled = scaler.transform(features_array)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0]
        
        # Prepare response
        result = {
            'prediction': int(prediction),
            'probability': {
                'no_disease': float(probability[0]),
                'disease': float(probability[1])
            },
            'risk_level': 'High' if probability[1] > 0.7 else 'Medium' if probability[1] > 0.4 else 'Low'
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/train', methods=['POST'])
def train():
    """Retrain the model"""
    try:
        accuracy = train_model()
        return jsonify({'message': f'Model retrained successfully with accuracy: {accuracy:.2f}'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Load or train model on startup
    load_model()
    app.run(debug=True, host='0.0.0.0', port=5000)
