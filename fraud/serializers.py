from rest_framework import serializers

class EmailTextSerializer(serializers.Serializer):
    email_text = serializers.CharField() 