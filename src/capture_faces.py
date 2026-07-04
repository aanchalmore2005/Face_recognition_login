import cv2
import os

def capture_faces():
    name = input("Enter your name: ").strip()
    
    if not name:
        print("Name cannot be empty")
        return
    
    # Create save directory
    save_path = os.path.join("my_faces", name)
    os.makedirs(save_path, exist_ok=True)
    
    # Initialize camera
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Error: Could not open camera")
        return
    
    # Get existing count
    existing_files = [f for f in os.listdir(save_path) if f.startswith('img_')]
    capture_count = len(existing_files)
    
    print("\n" + "="*50)
    print("   FACE CAPTURE SYSTEM")
    print("="*50)
    print(f"👤 Name: {name}")
    print(f"📁 Folder: {save_path}")
    print(f"📸 Existing images: {capture_count}")
    print("\nControls:")
    print("  'c' or SPACE  → Capture image")
    print("  'q'           → Quit")
    print("  'r'           → Reset/delete all images")
    print("="*50 + "\n")
    
    while True:
        ret, frame = camera.read()
        if not ret:
            print("❌ Camera error")
            break
        
        # Display info on frame
        display = frame.copy()
        h, w = display.shape[:2]
        
        # Background for text
        cv2.rectangle(display, (0, 0), (w, 80), (0, 0, 0), -1)
        cv2.putText(display, f"Name: {name} | Images: {capture_count}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display, "Press 'c' or SPACE to capture | 'q' to quit | 'r' to reset", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Show camera
        cv2.imshow("Face Capture", display)
        
        # Wait for key (1ms delay for smooth video)
        key = cv2.waitKey(1) & 0xFF
        
        # Capture - 'c' or SPACE
        if key == ord('c') or key == 32:
            capture_count += 1
            filename = os.path.join(save_path, f"img_{capture_count}.jpg")
            cv2.imwrite(filename, frame)
            print(f"✅ Captured: {filename}")
            
            # Flash effect
            flash = frame.copy()
            cv2.rectangle(flash, (0, 0), (w, h), (255, 255, 255), -1)
            cv2.imshow("Face Capture", flash)
            cv2.waitKey(100)
        
        # Reset - 'r'
        elif key == ord('r'):
            confirm = input(f"Delete all images for {name}? (y/n): ")
            if confirm.lower() == 'y':
                for f in os.listdir(save_path):
                    os.remove(os.path.join(save_path, f))
                capture_count = 0
                print("🔄 All images deleted")
        
        # Quit - 'q'
        elif key == ord('q'):
            print("\n👋 Closing camera...")
            break
    
    camera.release()
    cv2.destroyAllWindows()
    
    print("\n" + "="*50)
    print(f"✅ Total images captured: {capture_count}")
    print(f"📁 Saved in: {save_path}")
    print("="*50)
    
    if capture_count > 0:
        print("\n📌 Next Steps:")
        print("  1. Train model: python src/train.py")
        print("  2. Test: python src/recognize.py")
        print("  3. Run ATM: python src/atm_system.py")

if __name__ == "__main__":
    capture_faces()