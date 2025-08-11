import joblib
import os

def test_single_email(email_text):
    """Test the model with a single email"""
    
    # Load model and vectorizer
    model_path = os.path.join(os.path.dirname(__file__), 'fraud_model.joblib')
    vectorizer_path = os.path.join(os.path.dirname(__file__), 'vectorizer.joblib')
    
    try:
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None
    
    # Vectorize the email
    email_vector = vectorizer.transform([email_text])
    
    # Make prediction
    prediction = model.predict(email_vector)[0]
    prediction_prob = model.predict_proba(email_vector)[0]
    confidence = max(prediction_prob) * 100
    
    # Get result
    result = {
        'email_text': email_text,
        'prediction': 'FRAUD' if prediction == 1 else 'LEGITIMATE',
        'confidence': round(confidence, 2),
        'fraud_probability': round(prediction_prob[1] * 100, 2),
        'legitimate_probability': round(prediction_prob[0] * 100, 2)
    }
    
    return result

def main():
    # Test with a single email
    test_email = "Congratulations! You have won $1,000,000 in our lottery. Click here to claim your prize immediately. Send your bank details to receive the money."
    
    print("🔍 Testing Single Email")
    print("=" * 50)
    print(f"Email: {test_email}")
    print()
    
    result = test_single_email(test_email)
    
    if result:
        print("📊 RESULTS:")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']}%")
        print(f"Fraud Probability: {result['fraud_probability']}%")
        print(f"Legitimate Probability: {result['legitimate_probability']}%")
        
        print("\n📋 JSON Output for API:")
        import json
        print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main() 