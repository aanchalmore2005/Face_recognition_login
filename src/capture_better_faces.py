import cv2
import os
import time

def capture_better_faces():
    name = input("Enter your name: ").strip()
    
    if not name:
        print("Name cannot be empty")
        return
    
    save_path = os.path.join("my_faces", name)
    os.makedirs(save_path, exist_ok=True)
    
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("❌ Could not open camera")
        return
    
    # Get existing count
    existing_files = [f for f in os.listdir(save_path) if f.startswith('img_')]
    capture_count = len(existing_files)
    
    print("\n" + "="*60)
    print("   BETTER FACE CAPTURE SYSTEM")
    print("="*60)
    print(f"👤 Name: {name}")
    print(f"📁 Folder: {save_path}")
    print(f"📸 Existing images: {capture_count}")
    print("\n🎯 Tips for better recognition:")
    print("  • Keep your face centered in the frame")
    print("  • Try different angles (slight left, right, up, down)")
    print("  • Vary lighting (bright, dim, side-lit)")
    print("  • Change expressions (neutral, smile, serious)")
    print("  • Move closer and further from camera")
    print("  • Capture at least 30-40 images")
    print("\nControls:")
    print("  'c' or SPACE → Capture image")
    print("  'q'          → Quit")
    print("  'r'          → Reset/delete all images")
    print("="*60 + "\n")
    
    while True:
        ret, frame = camera.read()
        if not ret:
            print("❌ Camera error")
            break
        
        # Display info on frame
        display = frame.copy()
        h, w = display.shape[:2]
        
        # Background for text
        cv2.rectangle(display, (0, 0), (w, 100), (0, 0, 0), -1)
        cv2.putText(display, f"Name: {name} | Images: {capture_count}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display, "Press 'c' or SPACE to capture | 'q' to quit | 'r' to reset", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(display, f"Target: 30+ images for good recognition", 
                   (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        # Face detection box
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        for (x, y, w_f, h_f) in faces:
            cv2.rectangle(display, (x, y), (x+w_f, y+h_f), (0, 255, 0), 2)
            cv2.putText(display, "Face Detected", (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        cv2.imshow("Better Face Capture", display)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('c') or key == 32:  # 'c' or SPACE
            if len(faces) > 0:
                capture_count += 1
                filename = os.path.join(save_path, f"img_{capture_count}.jpg")
                cv2.imwrite(filename, frame)
                print(f"✅ Captured {capture_count} images")
                
                # Flash effect
                flash = frame.copy()
                cv2.rectangle(flash, (0, 0), (w, h), (255, 255, 255), -1)
                cv2.imshow("Better Face Capture", flash)
                cv2.waitKey(100)
            else:
                print("⚠️  No face detected! Please position your face in frame.")
        
        elif key == ord('r'):
            confirm = input(f"Delete all images for {name}? (y/n): ")
            if confirm.lower() == 'y':
                for f in os.listdir(save_path):
                    if f.startswith('img_'):
                        os.remove(os.path.join(save_path, f))
                capture_count = 0
                print("🔄 All images deleted")
        
        elif key == ord('q'):
            print("\n👋 Closing camera...")
            break
    
    camera.release()
    cv2.destroyAllWindows()
    
    print("\n" + "="*60)
    print(f"✅ Total images captured: {capture_count}")
    print("="*60)
    
    if capture_count < 30:
        print(f"\n⚠️  Only {capture_count} images. Try to capture at least 30 for better recognition.")
    else:
        print("\n✅ Great! You have enough images.")
    
    if capture_count > 0:
        print("\n📌 Next Steps:")
        print("  1. Train model: python src/train_only_my_face.py")
        print("  2. Test: python src/recognize.py")

if __name__ == "__main__":
    capture_better_faces()