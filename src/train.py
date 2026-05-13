import os
import cv2
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
from feature_extraction import extract_hsv_histogram

def load_data(data_dir):
    features = []
    labels = []
    
    classes = {'no_hard_hats': 0, 'hard_hats': 1}
    
    for class_name, label in classes.items():
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.exists(class_dir):
            print(f"Warning: Directory {class_dir} not found. Skipping.")
            continue
            
        for filename in os.listdir(class_dir):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(class_dir, filename)
                image = cv2.imread(img_path)
                
                if image is not None:
                    # Resize to a consistent size (e.g., assuming these are cropped head regions)
                    image = cv2.resize(image, (64, 64))
                    hist = extract_hsv_histogram(image)
                    features.append(hist)
                    labels.append(label)
                    
    return np.array(features), np.array(labels)

def train_model(data_dir, model_save_path):
    print("Loading data and extracting features...")
    X, y = load_data(data_dir)
    
    if len(X) == 0:
        print("Error: No data loaded. Please check your data directory structure.")
        print("Expected structure:")
        print("  data/hard_hats/*.jpg")
        print("  data/no_hard_hats/*.jpg")
        return
        
    print(f"Loaded {len(X)} samples.")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize Random Forest Classifier
    print("Training Random Forest Classifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    # Evaluate
    print("Evaluating model...")
    y_pred = clf.predict(X_test)
    
    print("\nAccuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=['No Hard Hat', 'Hard Hat']))
    
    # Save model
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    joblib.dump(clf, model_save_path)
    print(f"\nModel saved to {model_save_path}")

if __name__ == "__main__":
    data_directory = os.path.join(os.path.dirname(__file__), '..', 'data')
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'rf_hsv_model.pkl')
    
    train_model(data_directory, model_path)
