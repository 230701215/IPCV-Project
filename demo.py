import os
import sys
import glob
import random
import subprocess

def get_python_executable():
    # If a virtual environment exists in the current directory, use its python
    venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'venv', 'Scripts', 'python.exe')
    if os.path.exists(venv_python):
        return venv_python
    return sys.executable

def print_menu():
    print("="*40)
    print(" Worker PPE Safety Compliance Detection ")
    print("="*40)
    print("1. Train the model")
    print("2. Run detection (Webcam)")
    print("3. Run detection on an image/video file")
    print("0. Exit")
    print("="*40)

def main():
    python_cmd = get_python_executable()
    
    while True:
        print_menu()
        choice = input("Select an option: ")
        
        if choice == '1':
            print("\nStarting training...")
            subprocess.run([python_cmd, "src/train.py"])
            
        elif choice == '2':
            print("\nStarting detection on Webcam...")
            subprocess.run([python_cmd, "src/detect.py", "--input", "0"])
            
        elif choice == '3':
            file_path = input("\nEnter the path to the image/video file: ")
            # Remove quotes if user pastes them
            file_path = file_path.strip('"').strip("'")
            if os.path.exists(file_path):
                if os.path.isdir(file_path):
                    images = glob.glob(os.path.join(file_path, "*.jpg")) + glob.glob(os.path.join(file_path, "*.png"))
                    if images:
                        file_path = random.choice(images)
                        print(f"\nDirectory provided. Selected random image: {file_path}")
                    else:
                        print("\nError: No images found in the directory.")
                        continue
                        
                print(f"\nStarting detection on {file_path}...")
                subprocess.run([python_cmd, "src/detect.py", "--input", file_path])
            else:
                print("\nError: File or directory not found.")
                
        elif choice == '0':
            print("Exiting...")
            break
            
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    # Ensure working directory is the script directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
