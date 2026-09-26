import os
import cv2
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, jsonify, Response, session, redirect, url_for
import warnings
warnings.filterwarnings('ignore')

from dotenv import load_dotenv
load_dotenv()

from config import Config

import firebase_admin
from firebase_admin import credentials, firestore

try:
    cred = credentials.Certificate(Config.FIREBASE_CREDENTIALS)
    firebase_admin.initialize_app(cred)
    db = firestore.client()
    print("✅ Firebase connected")
except Exception as e:
    print(f"❌ Firebase error: {e}")
    db = None

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from recognize_enhanced import FaceRecognizer

app = Flask(__name__)
app.secret_key = Config.SECRET_KEY

recognizer = FaceRecognizer(threshold=Config.FACE_THRESHOLD)
camera = None

def get_camera():
    global camera
    if camera is None:
        camera = cv2.VideoCapture(Config.CAMERA_INDEX)
        if not camera.isOpened():
            camera = None
    return camera

def generate_frames():
    cap = get_camera()
    if cap is None:
        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(placeholder, "Camera Not Available", (50, 240), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        ret, buffer = cv2.imencode('.jpg', placeholder)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        return
    
    while True:
        success, frame = cap.read()
        if not success:
            break
        
        faces = recognizer.detect_faces(frame)
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 123, 255), 2)
            cv2.putText(frame, "Face Detected", (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 123, 255), 2)
        
        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

def get_user_data(user_id):
    if db is None:
        return {'balance': 0, 'pin': '0000', 'transactions': []}
    
    try:
        doc_ref = db.collection('users').document(user_id)
        doc = doc_ref.get()
        if doc.exists:
            data = doc.to_dict()
            return {
                'balance': data.get('balance', 0),
                'pin': data.get('pin', '0000'),
                'transactions': data.get('transactions', [])
            }
        else:
            user_data = {
                'balance': 0,
                'pin': '0000',
                'transactions': [],
                'created_at': datetime.now().isoformat()
            }
            doc_ref.set(user_data)
            return user_data
    except Exception as e:
        print(f"Firebase error: {e}")
        return {'balance': 0, 'pin': '0000', 'transactions': []}

def update_user_data(user_id, data):
    if db is None:
        return False
    try:
        db.collection('users').document(user_id).update(data)
        return True
    except Exception as e:
        print(f"Update error: {e}")
        return False

def add_transaction(user_id, trans_type, amount):
    user_data = get_user_data(user_id)
    if not user_data:
        return False
    
    current_balance = user_data['balance']
    new_balance = current_balance + amount if trans_type == 'deposit' else current_balance - amount
    
    transaction = {
        'type': trans_type,
        'amount': amount,
        'balance': new_balance,
        'date': datetime.now().strftime('%Y-%m-%d %H:%M')
    }
    
    transactions = user_data.get('transactions', [])
    transactions.append(transaction)
    
    update_user_data(user_id, {
        'balance': new_balance,
        'transactions': transactions
    })
    
    return True

@app.route('/')
def index():
    return render_template('index.html',
                         accuracy=recognizer.model_accuracy,
                         far=recognizer.far,
                         frr=recognizer.frr,
                         threshold=recognizer.threshold)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/dashboard')
def dashboard():
    # Check if user is logged in
    if 'user' not in session:
        return redirect(url_for('index'))
    
    user_data = get_user_data(session['user'])
    return render_template('dashboard.html',
                         user=session['user'],
                         balance=user_data['balance'])

@app.route('/balance')
def balance():
    if 'user' not in session:
        return redirect(url_for('index'))
    user_data = get_user_data(session['user'])
    return render_template('balance.html',
                         user=session['user'],
                         balance=user_data['balance'])

@app.route('/withdraw')
def withdraw():
    if 'user' not in session:
        return redirect(url_for('index'))
    user_data = get_user_data(session['user'])
    return render_template('withdraw.html',
                         user=session['user'],
                         balance=user_data['balance'])

@app.route('/deposit')
def deposit():
    if 'user' not in session:
        return redirect(url_for('index'))
    user_data = get_user_data(session['user'])
    return render_template('deposit.html',
                         user=session['user'],
                         balance=user_data['balance'])

@app.route('/statement')
def statement():
    if 'user' not in session:
        return redirect(url_for('index'))
    user_data = get_user_data(session['user'])
    return render_template('statement.html',
                         user=session['user'],
                         balance=user_data['balance'],
                         transactions=user_data.get('transactions', [])[-10:])

@app.route('/change_pin')
def change_pin():
    if 'user' not in session:
        return redirect(url_for('index'))
    return render_template('change_pin.html', user=session['user'])

@app.route('/api/auth/login', methods=['POST'])
def login():
    try:
        cap = get_camera()
        if cap is None:
            return jsonify({'success': False, 'message': 'Camera not available'})
        
        ret, frame = cap.read()
        if not ret:
            return jsonify({'success': False, 'message': 'Camera error'})
        
        faces = recognizer.detect_faces(frame)
        if len(faces) == 0:
            return jsonify({'success': False, 'message': 'No face detected'})
        
        x, y, w, h = faces[0]
        face = frame[y:y+h, x:x+w]
        name, distance, matched, confidence = recognizer.recognize_face(face)
        
        if not matched:
            return jsonify({
                'success': False,
                'message': f'Unknown face (distance: {distance:.3f})'
            })
        
        # Set session BEFORE returning
        session['user'] = name
        session.permanent = True
        
        user_data = get_user_data(name)
        
        return jsonify({
            'success': True,
            'user': name,
            'balance': user_data['balance'],
            'confidence': f'{confidence:.1%}',
            'distance': f'{distance:.4f}',
            'message': f'Welcome {name}!'
        })
            
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

@app.route('/api/auth/logout', methods=['POST'])
def logout():
    session.pop('user', None)
    return jsonify({'success': True, 'message': 'Logged out'})

@app.route('/api/atm/withdraw', methods=['POST'])
def withdraw_api():
    if 'user' not in session:
        return jsonify({'success': False, 'message': 'Not authenticated'})
    
    data = request.get_json()
    amount = float(data.get('amount', 0))
    user = session['user']
    user_data = get_user_data(user)
    
    if amount <= 0:
        return jsonify({'success': False, 'message': 'Invalid amount'})
    
    if amount > user_data['balance']:
        return jsonify({'success': False, 'message': f'Insufficient balance. Available: {user_data["balance"]:.2f}'})
    
    if add_transaction(user, 'withdraw', amount):
        new_data = get_user_data(user)
        return jsonify({
            'success': True,
            'balance': new_data['balance'],
            'message': f'Withdrew {amount:.2f} successfully'
        })
    
    return jsonify({'success': False, 'message': 'Transaction failed'})

@app.route('/api/atm/deposit', methods=['POST'])
def deposit_api():
    if 'user' not in session:
        return jsonify({'success': False, 'message': 'Not authenticated'})
    
    data = request.get_json()
    amount = float(data.get('amount', 0))
    user = session['user']
    
    if amount <= 0:
        return jsonify({'success': False, 'message': 'Invalid amount'})
    
    if add_transaction(user, 'deposit', amount):
        new_data = get_user_data(user)
        return jsonify({
            'success': True,
            'balance': new_data['balance'],
            'message': f'Deposited {amount:.2f} successfully'
        })
    
    return jsonify({'success': False, 'message': 'Transaction failed'})

@app.route('/api/atm/pin', methods=['POST'])
def change_pin_api():
    if 'user' not in session:
        return jsonify({'success': False, 'message': 'Not authenticated'})
    
    data = request.get_json()
    old_pin = data.get('old_pin', '')
    new_pin = data.get('new_pin', '')
    user = session['user']
    user_data = get_user_data(user)
    
    if user_data['pin'] != old_pin:
        return jsonify({'success': False, 'message': 'Incorrect old PIN'})
    
    if len(new_pin) != 4 or not new_pin.isdigit():
        return jsonify({'success': False, 'message': 'PIN must be 4 digits'})
    
    if update_user_data(user, {'pin': new_pin}):
        return jsonify({'success': True, 'message': 'PIN changed successfully'})
    
    return jsonify({'success': False, 'message': 'Failed to change PIN'})

@app.route('/api/system/metrics')
def get_metrics():
    return jsonify({
        'accuracy': f'{recognizer.model_accuracy:.2f}%',
        'far': f'{recognizer.far:.3f}%',
        'frr': f'{recognizer.frr:.3f}%',
        'threshold': f'{recognizer.threshold:.2f}'
    })

if __name__ == '__main__':
    print("\n" + "="*50)
    print("   ATM Face Recognition System")
    print("="*50)
    print(f"Model: {recognizer.model_name}")
    print(f"Accuracy: {recognizer.model_accuracy:.2f}%")
    print(f"FAR: {recognizer.far:.2f}%")
    print(f"FRR: {recognizer.frr:.2f}%")
    print("="*50)
    print("\nServer running at: http://127.0.0.1:5000")
    print("Press CTRL+C to stop\n")
    
    app.run(debug=False, host='0.0.0.0', port=5000)


    #  venv310\Scripts\activate
    # python app.py