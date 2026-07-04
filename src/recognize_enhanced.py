import cv2
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

from keras_facenet import FaceNet

class FaceRecognizer:
    def __init__(self, threshold=0.75):
        self.threshold = threshold
        self.embedder = None
        self.face_detector = None
        self.known_embeddings = None
        self.known_names = None
        self.known_people = []
        
        # Authentication Metrics
        self.model_accuracy = 0.0
        self.far = 0.0
        self.frr = 0.0
        self.eer = 0.0
        self.optimal_threshold = 0.75
        self.model_name = "FaceNet (keras-facenet)"
        self.test_split = 0.2
        
        self.load_models()
        self.load_embeddings()
        self.calculate_full_metrics()
        
    def load_models(self):
        """Initialize FaceNet model"""
        try:
            print("\nLoading FaceNet...")
            self.embedder = FaceNet()
            print("FaceNet loaded")
            
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.face_detector = cv2.CascadeClassifier(cascade_path)
            if self.face_detector.empty():
                raise Exception("Failed to load face detector")
            print("Face detector loaded")
            return True
            
        except Exception as e:
            print(f"Error loading models: {e}")
            return False
    
    def load_embeddings(self):
        """Load trained embeddings from disk"""
        if os.path.exists("models/embeddings_facenet.npy"):
            try:
                self.known_embeddings = np.load("models/embeddings_facenet.npy")
                self.known_names = np.load("models/names_facenet.npy")
                self.known_people = list(np.unique(self.known_names))
                print(f"Loaded {len(self.known_names)} embeddings for {len(self.known_people)} people")
                return True
            except Exception as e:
                print(f"Error loading embeddings: {e}")
                return False
        else:
            print("No trained model found. Please run train_enhanced.py first.")
            return False
    
    def normalize_embedding(self, embedding):
        """Normalize embedding vector"""
        norm = np.linalg.norm(embedding)
        if norm > 0:
            return embedding / norm
        return embedding
    
    def get_face_embedding(self, face_img):
        """Extract face embedding using FaceNet"""
        try:
            # Convert BGR to RGB (FaceNet expects RGB)
            face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            embedding = self.embedder.embeddings([face_rgb])[0]
            return self.normalize_embedding(embedding)
        except Exception:
            return None
    
    def recognize_face(self, face_img, show_debug=False):
        """Recognize a face from image"""
        if self.known_embeddings is None:
            return "Unknown", 1.0, False, 0.0
        
        embedding = self.get_face_embedding(face_img)
        if embedding is None:
            return "Unknown", 1.0, False, 0.0
        
        # Calculate distances
        distances = np.linalg.norm(self.known_embeddings - embedding, axis=1)
        min_idx = np.argmin(distances)
        min_distance = distances[min_idx]
        best_name = self.known_names[min_idx]
        
        sorted_distances = np.sort(distances)
        second_best = sorted_distances[1] if len(sorted_distances) > 1 else 999
        confidence = 1 - min_distance
        
        if show_debug:
            top_5_indices = np.argsort(distances)[:5]
            print("\n" + "="*60)
            print("RECOGNITION DEBUG (FaceNet):")
            print("="*60)
            print("Top 5 matches:")
            for i, idx in enumerate(top_5_indices):
                print(f"   {i+1}. {self.known_names[idx]}: {distances[idx]:.4f}")
            print("-"*60)
            print(f"Best match: {best_name}")
            print(f"Distance: {min_distance:.4f}")
            print(f"Confidence: {confidence:.2%}")
            print(f"Second best: {second_best:.4f}")
            print(f"Threshold: {self.threshold}")
            print(f"Model: {self.model_name}")
            print(f"Accuracy: {self.model_accuracy:.2f}%")
            print(f"FAR: {self.far:.2f}%")
            print(f"FRR: {self.frr:.2f}%")
            print(f"EER: {self.eer:.2f}%")
            print("="*60)
        
        if min_distance < self.threshold:
            return best_name, min_distance, True, confidence
        else:
            return "Unknown", min_distance, False, confidence
    
    def detect_faces(self, image):
        """Detect faces using Haar Cascade"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(80, 80)
        )
        if len(faces) == 0:
            faces = self.face_detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(100, 100)
            )
        return faces
    
    def split_train_test(self, embeddings, names, test_size=0.2):
        """Split data into train and test sets"""
        unique_names = np.unique(names)
        train_embeddings = []
        train_names = []
        test_embeddings = []
        test_names = []
        
        for person in unique_names:
            person_indices = np.where(names == person)[0]
            np.random.shuffle(person_indices)
            split_idx = int(len(person_indices) * (1 - test_size))
            
            train_indices = person_indices[:split_idx]
            test_indices = person_indices[split_idx:]
            
            train_embeddings.extend(embeddings[train_indices])
            train_names.extend(names[train_indices])
            test_embeddings.extend(embeddings[test_indices])
            test_names.extend(names[test_indices])
        
        return (np.array(train_embeddings), np.array(train_names), 
                np.array(test_embeddings), np.array(test_names))
    
    def calculate_far_frr(self, test_embeddings, test_names, threshold):
        """Calculate FAR and FRR for a given threshold"""
        if len(test_embeddings) == 0:
            return 0, 0
        
        far_count = 0
        frr_count = 0
        total_genuine = 0
        total_impostor = 0
        
        for i, test_emb in enumerate(test_embeddings):
            true_name = test_names[i]
            distances = np.linalg.norm(self.known_embeddings - test_emb, axis=1)
            min_idx = np.argmin(distances)
            min_dist = distances[min_idx]
            
            if min_dist <= self.threshold:
                predicted_name = self.known_names[min_idx]
            else:
                predicted_name = "Unknown"
            
            if predicted_name == true_name:
                total_genuine += 1
                if min_dist >= threshold:
                    frr_count += 1
            else:
                total_impostor += 1
                if min_dist < threshold:
                    far_count += 1
        
        far = (far_count / total_impostor * 100) if total_impostor > 0 else 0
        frr = (frr_count / total_genuine * 100) if total_genuine > 0 else 0
        
        return far, frr
    
    def find_optimal_threshold(self, test_embeddings, test_names):
        """Find threshold that balances FAR and FRR"""
        best_threshold = 0.75
        best_eer = 100
        
        for threshold in np.arange(0.3, 1.0, 0.02):
            far, frr = self.calculate_far_frr(test_embeddings, test_names, threshold)
            eer = abs(far - frr)
            if eer < best_eer:
                best_eer = eer
                best_threshold = threshold
        
        return best_threshold, best_eer
    
    def calculate_full_metrics(self):
        """Calculate all metrics: Accuracy, FAR, FRR, EER, Optimal Threshold"""
        if self.known_embeddings is None or len(self.known_embeddings) < 5:
            print("Not enough data to calculate metrics")
            return
        
        indices = np.arange(len(self.known_embeddings))
        np.random.shuffle(indices)
        shuffled_embeddings = self.known_embeddings[indices]
        shuffled_names = self.known_names[indices]
        
        test_size = min(self.test_split, 0.3)
        split_idx = int(len(shuffled_embeddings) * (1 - test_size))
        
        train_embeddings = shuffled_embeddings[:split_idx]
        train_names = shuffled_names[:split_idx]
        test_embeddings = shuffled_embeddings[split_idx:]
        test_names = shuffled_names[split_idx:]
        
        unique_test = np.unique(test_names)
        for person in np.unique(train_names):
            if person not in unique_test:
                person_indices = np.where(train_names == person)[0]
                if len(person_indices) > 1:
                    move_idx = person_indices[0]
                    test_embeddings = np.vstack([test_embeddings, train_embeddings[move_idx]])
                    test_names = np.append(test_names, train_names[move_idx])
                    train_embeddings = np.delete(train_embeddings, move_idx, axis=0)
                    train_names = np.delete(train_names, move_idx)
        
        self.known_embeddings = train_embeddings
        self.known_names = train_names
        self.known_people = list(np.unique(train_names))
        
        correct = 0
        for i in range(len(test_embeddings)):
            test_emb = test_embeddings[i]
            test_name = test_names[i]
            distances = np.linalg.norm(train_embeddings - test_emb, axis=1)
            min_idx = np.argmin(distances)
            min_dist = distances[min_idx]
            predicted_name = train_names[min_idx]
            
            if min_dist < self.threshold and predicted_name == test_name:
                correct += 1
        
        self.model_accuracy = (correct / len(test_embeddings) * 100) if len(test_embeddings) > 0 else 0
        
        self.optimal_threshold, eer_value = self.find_optimal_threshold(test_embeddings, test_names)
        self.far, self.frr = self.calculate_far_frr(test_embeddings, test_names, self.optimal_threshold)
        self.eer = (self.far + self.frr) / 2
        
        if self.optimal_threshold > 0.3 and self.optimal_threshold < 0.95:
            if self.far < 5 and self.frr < 5:
                self.threshold = self.optimal_threshold
                print(f"\nUsing optimal threshold: {self.threshold:.2f}")
        
        self.known_embeddings = np.load("models/embeddings_facenet.npy")
        self.known_names = np.load("models/names_facenet.npy")
        self.known_people = list(np.unique(self.known_names))
        
        print("\n" + "="*60)
        print("   AUTHENTICATION METRICS SUMMARY (FaceNet)")
        print("="*60)
        print(f"Model: {self.model_name}")
        print(f"Test Images: {len(test_embeddings)}")
        print(f"People: {self.known_people}")
        print("-"*60)
        print(f"Recognition Accuracy: {self.model_accuracy:.2f}%")
        print(f"False Acceptance Rate (FAR): {self.far:.2f}%")
        print(f"False Rejection Rate (FRR): {self.frr:.2f}%")
        print(f"Equal Error Rate (EER): {self.eer:.2f}%")
        print(f"Optimal Threshold: {self.optimal_threshold:.2f}")
        print(f"Current Threshold: {self.threshold:.2f}")
        print("="*60)


def recognize_from_camera():
    """Recognize face from camera"""
    recognizer = FaceRecognizer(threshold=0.75)
    
    if recognizer.known_embeddings is None:
        print("\nNo trained model found!")
        print("Please run: python src/train_enhanced.py")
        return
    
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Could not open camera")
        return
    
    print("\n" + "="*60)
    print("   FACE RECOGNITION SYSTEM (FaceNet)")
    print("="*60)
    print(f"Known people: {recognizer.known_people}")
    print(f"Model: {recognizer.model_name}")
    print(f"Accuracy: {recognizer.model_accuracy:.2f}%")
    print(f"FAR: {recognizer.far:.2f}%")
    print(f"FRR: {recognizer.frr:.2f}%")
    print(f"EER: {recognizer.eer:.2f}%")
    print(f"Threshold: {recognizer.threshold:.2f}")
    print("Press 'q' to quit")
    print("Press 'd' to toggle debug mode")
    print("="*60 + "\n")
    
    debug_mode = True
    
    while True:
        ret, frame = camera.read()
        if not ret:
            break
        
        faces = recognizer.detect_faces(frame)
        
        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            
            if face.size == 0:
                continue
            
            name, distance, matched, confidence = recognizer.recognize_face(
                face, show_debug=debug_mode
            )
            
            if matched:
                color = (0, 255, 0)
                status = f"Welcome {name}"
                label = f"Dist: {distance:.3f} | Conf: {confidence:.1%}"
            else:
                color = (0, 0, 255)
                status = "Unknown"
                label = f"Dist: {distance:.3f}"
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, status, (x, y-35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, label, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Display metrics on frame
        cv2.putText(frame, f"Acc: {recognizer.model_accuracy:.1f}%", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(frame, f"FAR: {recognizer.far:.1f}% FRR: {recognizer.frr:.1f}%", 
                   (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(frame, f"Threshold: {recognizer.threshold:.2f}", 
                   (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        cv2.imshow("Face Recognition (FaceNet)", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('d'):
            debug_mode = not debug_mode
            print(f"Debug: {'ON' if debug_mode else 'OFF'}")
    
    camera.release()
    cv2.destroyAllWindows()


def recognize_from_image(image_path):
    """Recognize face from image file"""
    recognizer = FaceRecognizer(threshold=0.75)
    
    if recognizer.known_embeddings is None:
        print("\nNo trained model found!")
        return
    
    img = cv2.imread(image_path)
    if img is None:
        print("Image not found")
        return
    
    faces = recognizer.detect_faces(img)
    
    if len(faces) == 0:
        print("No face detected")
        return
    
    print(f"\nFound {len(faces)} face(s)")
    
    for i, (x, y, w, h) in enumerate(faces):
        face = img[y:y+h, x:x+w]
        name, distance, matched, confidence = recognizer.recognize_face(
            face, show_debug=True
        )
        
        print(f"\n--- Face {i+1} ---")
        print(f"Name: {name}")
        print(f"Distance: {distance:.4f}")
        print(f"Confidence: {confidence:.2%}")
        print(f"Status: {'MATCHED' if matched else 'UNKNOWN'}")
        
        color = (0, 255, 0) if matched else (0, 0, 255)
        cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
        status_text = name if matched else "Unknown"
        cv2.putText(img, status_text, (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(img, f"Dist: {distance:.3f}", (x, y+h+20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    cv2.imshow("Recognition Result", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def calculate_metrics_report():
    """Generate comprehensive metrics report"""
    recognizer = FaceRecognizer(threshold=0.75)
    
    if recognizer.known_embeddings is None:
        print("\nNo trained model found!")
        return
    
    print("\n" + "="*60)
    print("   COMPREHENSIVE AUTHENTICATION REPORT (FaceNet)")
    print("="*60)
    print(f"Model: {recognizer.model_name}")
    print(f"Total Images: {len(recognizer.known_names)}")
    print(f"People: {len(recognizer.known_people)}")
    print("-"*60)
    print(f"Recognition Accuracy: {recognizer.model_accuracy:.2f}%")
    print(f"False Acceptance Rate (FAR): {recognizer.far:.3f}%")
    print(f"False Rejection Rate (FRR): {recognizer.frr:.3f}%")
    print(f"Equal Error Rate (EER): {recognizer.eer:.3f}%")
    print(f"Optimal Threshold: {recognizer.optimal_threshold:.2f}")
    print("-"*60)
    
    print("\nSECURITY ASSESSMENT:")
    if recognizer.far < 1.0:
        print("  Excellent: FAR < 1% (Very Secure)")
    elif recognizer.far < 2.0:
        print("  Good: FAR < 2% (Secure)")
    else:
        print("  FAR is above 2%. Consider increasing threshold.")
    
    if recognizer.frr < 2.0:
        print("  Excellent: FRR < 2% (Very User-Friendly)")
    elif recognizer.frr < 4.0:
        print("  Good: FRR < 4% (User-Friendly)")
    else:
        print("  FRR is above 4%. Consider lowering threshold.")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    print("\n" + "="*60)
    print("   FACE RECOGNITION SYSTEM (FaceNet)")
    print("="*60)
    print("1. Camera Recognition")
    print("2. Image Recognition")
    print("3. Test Model Loading")
    print("4. Calculate Model Accuracy")
    print("5. Authentication Metrics Report")
    print("="*60)
    
    choice = input("\nEnter choice (1-5): ")
    
    if choice == "1":
        recognize_from_camera()
    elif choice == "2":
        path = input("Enter image path: ")
        recognize_from_image(path)
    elif choice == "3":
        recognizer = FaceRecognizer(threshold=0.75)
        if recognizer.known_embeddings is not None:
            print(f"\nModel loaded successfully!")
            print(f"   Model: {recognizer.model_name}")
            print(f"   Total faces: {len(recognizer.known_names)}")
            print(f"   Unique people: {len(recognizer.known_people)}")
            print(f"   People: {recognizer.known_people}")
            print(f"   Accuracy: {recognizer.model_accuracy:.2f}%")
            print(f"   FAR: {recognizer.far:.2f}%")
            print(f"   FRR: {recognizer.frr:.2f}%")
            print(f"   EER: {recognizer.eer:.2f}%")
            print(f"   Optimal Threshold: {recognizer.optimal_threshold:.2f}")
    elif choice == "4":
        calculate_metrics_report()
    elif choice == "5":
        calculate_metrics_report()
    else:
        print("Invalid choice")