import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    SECRET_KEY = os.getenv('SECRET_KEY', 'atm-secret-key-2024')
    FIREBASE_CREDENTIALS = os.getenv('FIREBASE_CREDENTIALS', 'firebase-key.json')
    FACE_THRESHOLD = float(os.getenv('FACE_THRESHOLD', 0.75))
    CAMERA_INDEX = int(os.getenv('CAMERA_INDEX', 0))