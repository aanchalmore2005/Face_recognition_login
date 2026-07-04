import cv2
import os
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import warnings
import time
warnings.filterwarnings('ignore')

def normalize_embedding(embedding):
    """Normalize embedding vector"""
    norm = np.linalg.norm(embedding)
    if norm > 0:
        return embedding / norm
    return embedding

def train_model():
    print("\n" + "="*60)
    print("   FACE RECOGNITION TRAINING")
    print("="*60)
    
    start_time = time.time()
    
    # Load pre-trained model
    print("\n📥 Loading MobileNetV2 model...")
    model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        pooling="avg"
    )
    print("✅ MobileNetV2 loaded")
    
    embeddings = []
    names = []
    processed_count = 0
    error_count = 0
    
    # Dataset paths
    DATASETS = [
        "dataset/train",
        "my_faces"
    ]
    
    for folder_path in DATASETS:
        if not os.path.exists(folder_path):
            print(f"⚠️  Folder not found: {folder_path}")
            continue
            
        print(f"\n📁 Processing: {folder_path}")
        
        people = [p for p in os.listdir(folder_path) 
                 if os.path.isdir(os.path.join(folder_path, p))]
        
        for person in people:
            person_path = os.path.join(folder_path, person)
            
            print(f"  👤 Processing: {person}")
            person_count = 0
            
            for img_name in os.listdir(person_path):
                if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                    
                img_path = os.path.join(person_path, img_name)
                img = cv2.imread(img_path)
                
                if img is None:
                    error_count += 1
                    continue
                
                try:
                    # Resize and preprocess
                    img = cv2.resize(img, (224, 224))
                    img = np.expand_dims(img, axis=0)
                    img = preprocess_input(img)
                    
                    # Get embedding
                    embedding = model.predict(img, verbose=0)[0]
                    
                    # Normalize embedding
                    embedding = normalize_embedding(embedding)
                    
                    embeddings.append(embedding)
                    names.append(person)
                    processed_count += 1
                    person_count += 1
                    
                except Exception as e:
                    error_count += 1
                    print(f"    ❌ Error processing {img_name}: {e}")
            
            print(f"    ✅ Processed {person_count} images for {person}")
    
    if len(embeddings) == 0:
        print("\n❌ No images processed. Please add images first.")
        return
    
    # Convert to numpy arrays
    embeddings = np.array(embeddings)
    names = np.array(names)
    
    # Save to models directory
    os.makedirs("models", exist_ok=True)
    
    np.save("models/embeddings.npy", embeddings)
    np.save("models/names.npy", names)
    
    elapsed_time = time.time() - start_time
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETED!")
    print("="*60)
    print(f"   Total images processed: {processed_count}")
    print(f"   Unique persons: {len(np.unique(names))}")
    print(f"   Errors: {error_count}")
    print(f"   Embedding shape: {embeddings.shape}")
    print(f"   Time taken: {elapsed_time:.2f} seconds")
    print("="*60)
    
    # Show GPU status
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"\n🚀 GPU Used: {gpus[0].name}")
        else:
            print("\n💻 CPU Used (GPU not detected)")
    except:
        pass

if __name__ == "__main__":
    train_model()