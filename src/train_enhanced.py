import cv2
import os
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from keras_facenet import FaceNet

def normalize_embedding(embedding):
    norm = np.linalg.norm(embedding)
    if norm > 0:
        return embedding / norm
    return embedding

def train_enhanced():
    print("\n" + "="*60)
    print("   TRAINING WITH FACENET (keras-facenet)")
    print("="*60)
    
    # Load FaceNet
    print("\nLoading FaceNet...")
    embedder = FaceNet()
    print("FaceNet loaded")
    
    if not os.path.exists("my_faces"):
        print("\nmy_faces folder not found!")
        return
    
    people = [p for p in os.listdir("my_faces") 
             if os.path.isdir(os.path.join("my_faces", p))]
    
    if not people:
        print("No people found in my_faces!")
        return
    
    print(f"\nFound {len(people)} person(s):")
    for p in people:
        img_count = len([f for f in os.listdir(os.path.join("my_faces", p)) 
                        if f.endswith(('.jpg', '.jpeg', '.png'))])
        print(f"   - {p}: {img_count} images")
    
    embeddings = []
    names = []
    
    for person in people:
        person_path = os.path.join("my_faces", person)
        images = [f for f in os.listdir(person_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        print(f"\nProcessing: {person} ({len(images)} images)")
        person_count = 0
        
        for img_name in images:
            img_path = os.path.join(person_path, img_name)
            img = cv2.imread(img_path)
            
            if img is None:
                continue
            
            try:
                # Face detection
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                face_cascade = cv2.CascadeClassifier(
                    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                )
                faces = face_cascade.detectMultiScale(gray, 1.1, 4)
                
                if len(faces) > 0:
                    x, y, w, h = faces[0]
                    face = img[y:y+h, x:x+w]
                    
                    # FaceNet expects RGB
                    face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                    
                    # Get embedding using keras-facenet
                    embedding = embedder.embeddings([face_rgb])[0]
                    embedding = normalize_embedding(embedding)
                    
                    embeddings.append(embedding)
                    names.append(person)
                    person_count += 1
                    
            except Exception as e:
                print(f"   Error: {e}")
        
        print(f"   Processed {person_count} images for {person}")
    
    if len(embeddings) == 0:
        print("\nNo faces processed!")
        return
    
    os.makedirs("models", exist_ok=True)
    np.save("models/embeddings_facenet.npy", np.array(embeddings))
    np.save("models/names_facenet.npy", np.array(names))
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED!")
    print("="*60)
    print(f"   Total faces: {len(embeddings)}")
    print(f"   People: {list(np.unique(names))}")
    print("="*60)

if __name__ == "__main__":
    train_enhanced()