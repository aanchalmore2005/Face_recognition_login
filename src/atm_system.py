import cv2
import numpy as np
import os
from datetime import datetime
from recognize_enhanced import FaceRecognizer
import warnings
warnings.filterwarnings('ignore')

class ATMSystem:
    def __init__(self, threshold=None):
        self.recognizer = FaceRecognizer(threshold=threshold if threshold else 0.75)
        self.current_user = None
        self.is_authenticated = False
        self.balance = 500.00
        self.transactions = []
        self.pin = "1234"
        self.login_attempts = 0
        self.max_attempts = 3
        
        if self.recognizer.known_embeddings is None:
            print("⚠️  No trained model found. Please run train_enhanced.py")
    
    def authenticate_user(self):
        print("\n" + "="*50)
        print("   ATM SYSTEM - FACE AUTHENTICATION")
        print("="*50)
        print(f"Known users: {self.recognizer.known_people}")
        print(f"Model: {self.recognizer.model_name}")
        print(f"Accuracy: {self.recognizer.model_accuracy:.1f}%")
        print(f"FAR: {self.recognizer.far:.2f}%")
        print(f"FRR: {self.recognizer.frr:.2f}%")
        print(f"Threshold: {self.recognizer.threshold:.2f}")
        print("\nPlease look at the camera...")
        print(f"Attempts: {self.max_attempts}")
        print("="*50 + "\n")
        
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            print("❌ Could not open camera")
            return False
        
        attempts = 0
        
        while attempts < self.max_attempts:
            ret, frame = camera.read()
            if not ret:
                break
            
            display_frame = frame.copy()
            cv2.putText(display_frame, f"Attempt {attempts+1}/{self.max_attempts}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_frame, f"FAR: {self.recognizer.far:.1f}% FRR: {self.recognizer.frr:.1f}%", 
                       (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            faces = self.recognizer.detect_faces(frame)
            
            if len(faces) == 0:
                cv2.putText(display_frame, "No face detected", (50, 130), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow("ATM Authentication", display_frame)
                cv2.waitKey(500)
                attempts += 1
                continue
            
            for (x, y, w, h) in faces:
                face = frame[y:y+h, x:x+w]
                name, distance, matched, confidence = self.recognizer.recognize_face(face)
                
                color = (0, 255, 0) if matched else (0, 0, 255)
                cv2.rectangle(display_frame, (x, y), (x+w, y+h), color, 2)
                
                if matched:
                    cv2.putText(display_frame, f"Welcome {name}!", (x, y-30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(display_frame, f"Confidence: {confidence:.1%}", 
                               (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    cv2.imshow("ATM Authentication", display_frame)
                    cv2.waitKey(1500)
                    
                    self.current_user = name
                    self.is_authenticated = True
                    self.login_attempts = attempts + 1
                    camera.release()
                    cv2.destroyAllWindows()
                    print(f"\n✅ Welcome {name}!")
                    print(f"✅ Recognized in {self.login_attempts} attempt(s)")
                    print(f"✅ Confidence: {confidence:.1%}")
                    print(f"✅ FAR: {self.recognizer.far:.2f}% | FRR: {self.recognizer.frr:.2f}%")
                    return True
                else:
                    cv2.putText(display_frame, "Unknown Face", (x, y-30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.putText(display_frame, f"Attempt {attempts+1}/{self.max_attempts}", 
                               (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                    cv2.imshow("ATM Authentication", display_frame)
                    cv2.waitKey(1500)
                    attempts += 1
                    break
            
            if attempts >= self.max_attempts:
                break
        
        camera.release()
        cv2.destroyAllWindows()
        print("\n❌ Authentication failed after 3 attempts")
        return False
    
    def show_menu(self):
        if not self.is_authenticated:
            print("❌ Please authenticate first")
            return
        
        print("\n" + "="*50)
        print(f"   WELCOME {self.current_user.upper()}")
        print("="*50)
        print(f"   Balance: ${self.balance:.2f}")
        print("-"*50)
        print("1. Check Balance")
        print("2. Deposit Money")
        print("3. Withdraw Money")
        print("4. Mini Statement")
        print("5. Change PIN")
        print("6. Logout")
        print("="*50)
        
        choice = input("\nEnter your choice (1-6): ")
        
        if choice == "1":
            self.check_balance()
        elif choice == "2":
            self.deposit()
        elif choice == "3":
            self.withdraw()
        elif choice == "4":
            self.mini_statement()
        elif choice == "5":
            self.change_pin()
        elif choice == "6":
            self.logout()
        else:
            print("❌ Invalid choice")
    
    def check_balance(self):
        print(f"\n💰 Your current balance: ${self.balance:.2f}")
    
    def deposit(self):
        try:
            amount = float(input("\n💰 Enter amount to deposit: $"))
            if amount > 0:
                self.balance += amount
                self.transactions.append(f"Deposit: +${amount:.2f}")
                print(f"✅ ${amount:.2f} deposited")
                print(f"   New balance: ${self.balance:.2f}")
            else:
                print("❌ Invalid amount")
        except ValueError:
            print("❌ Invalid input")
    
    def withdraw(self):
        try:
            amount = float(input("\n💰 Enter amount to withdraw: $"))
            if amount > 0 and amount <= self.balance:
                self.balance -= amount
                self.transactions.append(f"Withdraw: -${amount:.2f}")
                print(f"✅ ${amount:.2f} withdrawn")
                print(f"   Remaining balance: ${self.balance:.2f}")
            else:
                print("❌ Insufficient balance")
        except ValueError:
            print("❌ Invalid input")
    
    def mini_statement(self):
        print("\n📄 Mini Statement")
        print("-" * 30)
        print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print(f"Balance: ${self.balance:.2f}")
        print("\nLast 5 transactions:")
        if len(self.transactions) == 0:
            print("  No transactions yet")
        else:
            for t in self.transactions[-5:]:
                print(f"  - {t}")
    
    def change_pin(self):
        print("\n🔐 Change PIN")
        old_pin = input("Enter old PIN: ")
        if old_pin == self.pin:
            new_pin = input("Enter new PIN (4 digits): ")
            if len(new_pin) == 4 and new_pin.isdigit():
                self.pin = new_pin
                print("✅ PIN changed")
            else:
                print("❌ PIN must be 4 digits")
        else:
            print("❌ Incorrect PIN")
    
    def logout(self):
        print(f"\n👋 Goodbye {self.current_user}")
        self.current_user = None
        self.is_authenticated = False

def main():
    atm = ATMSystem(threshold=0.75)
    
    print("\n" + "="*50)
    print("   ATM SYSTEM - FACE RECOGNITION")
    print("="*50)
    print("Model: MobileNetV2 Enhanced")
    print(f"Accuracy: {atm.recognizer.model_accuracy:.1f}%")
    print(f"FAR: {atm.recognizer.far:.2f}%")
    print(f"FRR: {atm.recognizer.frr:.2f}%")
    print("This system uses face recognition for authentication.")
    print("No PIN or card required!")
    
    while True:
        print("\n" + "-"*50)
        print("1. Login (Face Authentication)")
        print("2. Exit")
        print("-"*50)
        
        choice = input("\nEnter choice (1-2): ")
        
        if choice == "1":
            if atm.authenticate_user():
                while atm.is_authenticated:
                    atm.show_menu()
            else:
                print("\n❌ Access Denied!")
        elif choice == "2":
            print("\nThank you for using ATM System. Goodbye!")
            break
        else:
            print("❌ Invalid choice")

if __name__ == "__main__":
    main()