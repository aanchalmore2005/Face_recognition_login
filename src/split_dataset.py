import os
import shutil
import random

def split_dataset():
    """Split LFW dataset into train and test"""
    source = "lfw_funneled"
    
    # Try alternative locations
    if not os.path.exists(source):
        source = "../lfw_funneled"
    
    if not os.path.exists(source):
        print(f"❌ Source folder '{source}' not found")
        print("Please download LFW dataset first")
        return
    
    train_path = "dataset/train"
    test_path = "dataset/test"
    
    # Create directories
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(test_path, exist_ok=True)
    
    minimum_images = 5
    total_train = 0
    total_test = 0
    
    print("\n=== Splitting Dataset ===")
    print(f"Source: {source}")
    print(f"Minimum images per person: {minimum_images}")
    print("-"*50)
    
    people = os.listdir(source)
    people = [p for p in people if os.path.isdir(os.path.join(source, p))]
    
    for person in people:
        person_folder = os.path.join(source, person)
        images = [f for f in os.listdir(person_folder) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if len(images) < minimum_images:
            continue
        
        random.shuffle(images)
        split = int(len(images) * 0.8)
        
        train_images = images[:split]
        test_images = images[split:]
        
        # Create person folders
        os.makedirs(f"{train_path}/{person}", exist_ok=True)
        os.makedirs(f"{test_path}/{person}", exist_ok=True)
        
        # Copy train images
        for img in train_images:
            shutil.copy(
                f"{person_folder}/{img}",
                f"{train_path}/{person}/{img}"
            )
        
        # Copy test images
        for img in test_images:
            shutil.copy(
                f"{person_folder}/{img}",
                f"{test_path}/{person}/{img}"
            )
        
        total_train += len(train_images)
        total_test += len(test_images)
        print(f"{person:20} Train: {len(train_images):3}  Test: {len(test_images):3}")
    
    print("-"*50)
    print(f"✅ Dataset split completed!")
    print(f"   Total train images: {total_train}")
    print(f"   Total test images: {total_test}")
    print(f"   Total people: {len(os.listdir(train_path))}")
    
if __name__ == "__main__":
    split_dataset()