# AI-Powered Heart Disease Diagnosis Tool

A sophisticated web application that uses machine learning to predict heart disease risk based on patient medical data. Built with Python Flask, scikit-learn, and modern web technologies.

## 🏥 Features

- **Advanced ML Model**: Uses Random Forest Classifier for accurate heart disease prediction
- **Comprehensive Input Form**: Collects 13 medical parameters including age, blood pressure, cholesterol, ECG results, and more
- **Real-time Analysis**: Instant prediction with probability scores and risk assessment
- **Modern UI**: Responsive design with professional medical interface
- **Risk Assessment**: Categorizes risk levels as Low, Medium, or High
- **Educational Tool**: Perfect for medical students, researchers, and healthcare professionals

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

### Installation

1. **Clone or download this repository**
   ```bash
   git clone <repository-url>
   cd "Heart Disease prediction"
   ```

2. **Install required packages**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python app.py
   ```

4. **Open your browser**
   Navigate to `http://localhost:5000`

## 📊 Medical Parameters

The application analyzes the following medical parameters:

### Basic Information
- **Age**: Patient's age in years (29-80)
- **Sex**: Gender (Male/Female)

### Cardiovascular Data
- **Chest Pain Type**: 
  - Typical Angina
  - Atypical Angina
  - Non-anginal Pain
  - Asymptomatic
- **Resting Blood Pressure**: Systolic pressure in mm Hg (94-200)
- **Serum Cholesterol**: Total cholesterol in mg/dl (126-564)
- **Fasting Blood Sugar**: > 120 mg/dl (Yes/No)

### Heart Rate & ECG
- **Maximum Heart Rate**: Achieved during exercise (71-202)
- **Resting ECG Results**:
  - Normal
  - ST-T Wave Abnormality
  - Left Ventricular Hypertrophy
- **Exercise Induced Angina**: Chest pain during exercise (Yes/No)

### Advanced Parameters
- **ST Depression**: Depression in mm (0-6.2)
- **Slope of Peak Exercise ST Segment**:
  - Upsloping
  - Flat
  - Downsloping
- **Number of Major Vessels**: Colored by fluoroscopy (0-3)
- **Thalassemia**: Blood disorder type
  - Normal
  - Fixed Defect
  - Reversible Defect

## 🧠 Machine Learning Model

### Algorithm
- **Random Forest Classifier** with 100 estimators
- **StandardScaler** for feature normalization
- **Train-Test Split** of 80-20 for validation

### Model Performance
- The model is trained on synthetic heart disease data
- Features are automatically scaled for optimal performance
- Provides both binary prediction and probability scores

### Data Preprocessing
- Automatic feature scaling using StandardScaler
- Handles missing values and data validation
- Generates synthetic training data if no dataset is available

## 🎨 User Interface

### Design Features
- **Responsive Design**: Works on desktop, tablet, and mobile
- **Professional Medical Theme**: Clean, trustworthy interface
- **Interactive Elements**: Smooth animations and transitions
- **Accessibility**: Screen reader friendly with proper ARIA labels
- **Loading States**: Visual feedback during analysis

### Color Scheme
- Primary: Medical red (#e74c3c) for heart-related elements
- Secondary: Professional blue (#3498db) for interactive elements
- Success: Green (#27ae60) for healthy predictions
- Warning: Orange (#f39c12) for medium risk
- Danger: Red (#e74c3c) for high risk

## 📁 Project Structure

```
Heart Disease prediction/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── templates/
│   └── index.html        # Main HTML template
├── static/
│   └── style.css         # CSS styling
└── heart_disease_data.csv # Generated training data (auto-created)
```

## 🔧 API Endpoints

### GET /
- **Description**: Main page with prediction form
- **Response**: HTML page

### POST /predict
- **Description**: Predict heart disease risk
- **Request Body**: JSON with medical parameters
- **Response**: JSON with prediction results
  ```json
  {
    "prediction": 0,
    "probability": {
      "no_disease": 0.75,
      "disease": 0.25
    },
    "risk_level": "Low"
  }
  ```

### POST /train
- **Description**: Retrain the model
- **Response**: JSON with training results

## 🛠️ Customization

### Adding New Features
1. **Modify the model**: Edit the `train_model()` function in `app.py`
2. **Update the form**: Add new input fields in `templates/index.html`
3. **Enhance styling**: Modify `static/style.css` for visual changes

### Using Real Data
Replace the synthetic data generation in `create_sample_data()` with your actual heart disease dataset.

## ⚠️ Important Disclaimers

- **Educational Purpose**: This tool is designed for educational and research purposes only
- **Not Medical Advice**: Results should not replace professional medical diagnosis
- **Consult Healthcare**: Always consult qualified healthcare professionals for medical decisions
- **Data Privacy**: No patient data is stored or transmitted to external servers

## 🔒 Security & Privacy

- All processing is done locally on your machine
- No data is sent to external servers
- Patient information is not stored permanently
- Model files are saved locally for performance

## 🐛 Troubleshooting

### Common Issues

1. **Port already in use**
   ```bash
   # Change port in app.py
   app.run(debug=True, host='0.0.0.0', port=5001)
   ```

2. **Module not found errors**
   ```bash
   pip install -r requirements.txt
   ```

3. **Model training fails**
   - Ensure you have write permissions in the project directory
   - Check available disk space

### Performance Optimization

- For better performance, consider using a production WSGI server like Gunicorn
- Implement caching for frequently accessed predictions
- Use a database for storing model results if needed

## 📈 Future Enhancements

- [ ] Integration with real medical databases
- [ ] Advanced ML models (XGBoost, Neural Networks)
- [ ] Patient history tracking
- [ ] Export functionality for medical reports
- [ ] Multi-language support
- [ ] API authentication and rate limiting

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Support

For questions, issues, or contributions, please open an issue in the repository or contact the development team.

---

**Remember**: This tool is for educational purposes only. Always consult with qualified healthcare professionals for medical decisions.
