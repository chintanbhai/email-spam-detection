import json
import joblib
import os
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

def load_model_and_vectorizer():
    """Load the trained model and vectorizer"""
    model_path = os.path.join(os.path.dirname(__file__), 'fraud_model.joblib')
    vectorizer_path = os.path.join(os.path.dirname(__file__), 'vectorizer.joblib')
    
    try:
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        print("✅ Model and vectorizer loaded successfully!")
        return model, vectorizer
    except FileNotFoundError as e:
        print(f"❌ Error: Could not find model files. Please run train_model.py first.")
        print(f"Missing files: {e}")
        return None, None
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None

def load_test_data():
    """Load test data from JSON file"""
    json_path = os.path.join(os.path.dirname(__file__), 'test_emails.json')
    
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"✅ Test data loaded successfully! {len(data['emails'])} emails found.")
        return data['emails']
    except FileNotFoundError:
        print(f"❌ Error: Could not find test_emails.json")
        return None
    except Exception as e:
        print(f"❌ Error loading test data: {e}")
        return None

def predict_emails(model, vectorizer, test_emails):
    """Predict fraud/legitimate for test emails"""
    results = []
    
    for email in test_emails:
        # Vectorize the email text
        email_vector = vectorizer.transform([email['text']])
        
        # Make prediction
        prediction = model.predict(email_vector)[0]
        prediction_prob = model.predict_proba(email_vector)[0]
        
        # Get confidence score
        confidence = max(prediction_prob)
        
        result = {
            'id': email['id'],
            'text': email['text'][:100] + "..." if len(email['text']) > 100 else email['text'],
            'expected_class': email['expected_class'],
            'predicted_class': int(prediction),
            'confidence': round(confidence * 100, 2),
            'description': email['description'],
            'correct': email['expected_class'] == prediction
        }
        results.append(result)
    
    return results

def print_results(results):
    """Print detailed results"""
    print("\n" + "="*80)
    print("FRAUD DETECTION TEST RESULTS")
    print("="*80)
    
    # Summary statistics
    total = len(results)
    correct = sum(1 for r in results if r['correct'])
    accuracy = (correct / total) * 100
    
    print(f"\n📊 SUMMARY:")
    print(f"Total emails tested: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {accuracy:.2f}%")
    
    # Detailed results
    print(f"\n📋 DETAILED RESULTS:")
    print("-" * 80)
    
    for result in results:
        status = "✅" if result['correct'] else "❌"
        predicted_label = "FRAUD" if result['predicted_class'] == 1 else "LEGITIMATE"
        expected_label = "FRAUD" if result['expected_class'] == 1 else "LEGITIMATE"
        
        print(f"{status} Email #{result['id']}: {result['description']}")
        print(f"   Expected: {expected_label} | Predicted: {predicted_label} | Confidence: {result['confidence']}%")
        print(f"   Text: {result['text']}")
        print()
    
    # Confusion matrix
    print("🔍 CONFUSION MATRIX:")
    y_true = [r['expected_class'] for r in results]
    y_pred = [r['predicted_class'] for r in results]
    
    cm = confusion_matrix(y_true, y_pred)
    print("           Predicted")
    print("           Legitimate  Fraud")
    print(f"Actual Legitimate    {cm[0][0]:2d}      {cm[0][1]:2d}")
    print(f"       Fraud         {cm[1][0]:2d}      {cm[1][1]:2d}")
    
    # Classification report
    print("\n📈 CLASSIFICATION REPORT:")
    print(classification_report(y_true, y_pred, target_names=['Legitimate', 'Fraud']))

def main():
    """Main function to run the test"""
    print("🚀 Starting Fraud Detection Model Test")
    print("="*50)
    
    # Load model and vectorizer
    model, vectorizer = load_model_and_vectorizer()
    if model is None or vectorizer is None:
        return
    
    # Load test data
    test_emails = load_test_data()
    if test_emails is None:
        return
    
    # Make predictions
    print("\n🔮 Making predictions...")
    results = predict_emails(model, vectorizer, test_emails)
    
    # Print results
    print_results(results)
    
    print("\n🎉 Test completed!")

if __name__ == "__main__":
    main() 