from django.shortcuts import render
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from .serializers import EmailTextSerializer
import joblib
import os

# Create your views here.

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'fraud_model.joblib')
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), 'vectorizer.joblib')
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)


class FraudPredictView(APIView):
    def post(self, request):
        serializer = EmailTextSerializer(data=request.data)
        if serializer.is_valid():
            email_text = serializer.validated_data['email_text']
            X_vec = vectorizer.transform([email_text])
            pred = model.predict(X_vec)[0]
            result = 'fraud' if pred == 1 else 'not_fraud'
            return Response({'prediction': result}, status=status.HTTP_200_OK)
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)
