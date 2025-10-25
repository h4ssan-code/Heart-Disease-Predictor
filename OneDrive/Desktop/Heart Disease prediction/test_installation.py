#!/usr/bin/env python3
"""
Test script to verify that all required packages are installed correctly.
Run this script after installing requirements.txt to ensure everything works.
"""

def test_imports():
    """Test all required imports"""
    try:
        import flask
        print("✓ Flask imported successfully")
    except ImportError as e:
        print(f"✗ Flask import failed: {e}")
        return False
    
    try:
        import pandas
        print("✓ Pandas imported successfully")
    except ImportError as e:
        print(f"✗ Pandas import failed: {e}")
        return False
    
    try:
        import numpy
        print("✓ NumPy imported successfully")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
    
    try:
        import sklearn
        print("✓ Scikit-learn imported successfully")
    except ImportError as e:
        print(f"✗ Scikit-learn import failed: {e}")
        return False
    
    try:
        import joblib
        print("✓ Joblib imported successfully")
    except ImportError as e:
        print(f"✗ Joblib import failed: {e}")
        return False
    
    return True

def test_model_creation():
    """Test if we can create a simple model"""
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        import numpy as np
        
        # Create dummy data
        X = np.random.rand(100, 5)
        y = np.random.randint(0, 2, 100)
        
        # Test scaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        print("✓ StandardScaler works correctly")
        
        # Test model
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_scaled, y)
        predictions = model.predict(X_scaled)
        print("✓ RandomForestClassifier works correctly")
        
        return True
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return False

def main():
    """Main test function"""
    print("Testing AI Heart Disease Diagnosis Tool Installation")
    print("=" * 50)
    
    # Test imports
    print("\n1. Testing package imports...")
    imports_ok = test_imports()
    
    # Test model creation
    print("\n2. Testing model creation...")
    model_ok = test_model_creation()
    
    # Summary
    print("\n" + "=" * 50)
    if imports_ok and model_ok:
        print("✓ All tests passed! The installation is working correctly.")
        print("\nYou can now run the application with: python app.py")
    else:
        print("✗ Some tests failed. Please check the error messages above.")
        print("\nTry reinstalling the requirements: pip install -r requirements.txt")
    
    return imports_ok and model_ok

if __name__ == "__main__":
    main()
