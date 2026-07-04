import numpy as np
import os
from collections import Counter

def check_model():
    print("\n=== Model Status Check ===\n")
    
    if not os.path.exists("models/embeddings.npy"):
        print("❌ No model found! Please run train.py first.")
        return
    
    embeddings = np.load("models/embeddings.npy")
    names = np.load("models/names.npy")
    
    print(f"✅ Embeddings shape: {embeddings.shape}")
    print(f"✅ Names shape: {names.shape}")
    
    if len(embeddings) != len(names):
        print(f"❌ Mismatch: Embeddings({len(embeddings)}) != Names({len(names)})")
        return
    
    print(f"\n📊 Statistics:")
    print(f"   Total faces: {len(names)}")
    
    unique_names = np.unique(names)
    print(f"   Unique people: {len(unique_names)}")
    
    # Show distribution
    name_counts = Counter(names)
    print(f"\n   Face count per person:")
    for name, count in name_counts.most_common(5):
        print(f"      {name}: {count} images")
    
    print("\n✅ Model check completed!")

if __name__ == "__main__":
    check_model()