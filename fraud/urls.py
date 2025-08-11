from django.urls import path
from . import views

urlpatterns = [
    path('predict/', views.FraudPredictView.as_view(), name='fraud-predict'),
] 