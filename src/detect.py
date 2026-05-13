import cv2
import numpy as np
import joblib
import os
import argparse
from feature_extraction import extract_hsv_histogram

def load_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Please train it first.")
    return joblib.load(model_path)

def detect_people(frame, hog):
    # Detect people in the image
    (rects, weights) = hog.detectMultiScale(frame, winStride=(4, 4), padding=(8, 8), scale=1.05)
    return rects

def process_frame(frame, model, hog):
    # Detect people
    rects = detect_people(frame, hog)
    
    for (x, y, w, h) in rects:
        # We assume the hard hat is in the upper 1/3 to 1/4 of the detected person
        head_h = int(h * 0.3)
        head_y = max(0, y - int(h * 0.1)) # Give a little margin above the head
        
        # Crop the head region
        head_crop = frame[head_y:head_y+head_h, x:x+w]
        
        if head_crop.size == 0:
            continue
            
        # Resize to match training data size
        head_crop_resized = cv2.resize(head_crop, (64, 64))
        
        # Extract features
        features = extract_hsv_histogram(head_crop_resized)
        
        # Predict
        prediction = model.predict([features])[0]
        
        # Draw bounding boxes
        color = (0, 255, 0) if prediction == 1 else (0, 0, 255) # Green for Safe, Red for Unsafe
        label = "Safe (Hat)" if prediction == 1 else "Unsafe (No Hat)"
        
        # Draw full person box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        
        # Draw head box
        cv2.rectangle(frame, (x, head_y), (x + w, head_y + head_h), (255, 0, 0), 1)
        
        # Put label text
        cv2.putText(frame, label, (x, max(0, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
    return frame

def run_detection(input_source, model_path, output_path=None):
    model = load_model(model_path)
    
    # Initialize HOG descriptor/person detector
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector()) # type: ignore
    
    cap = cv2.VideoCapture(input_source)
    if not cap.isOpened():
        print(f"Error opening video stream or file: {input_source}")
        return
        
    out = None
    if output_path:
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_width, frame_height)) # type: ignore

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        processed_frame = process_frame(frame, model, hog)
        
        if out:
            out.write(processed_frame)
            
        cv2.imshow('Worker PPE Safety Compliance Detection', processed_frame)
        
        # Press Q on keyboard to exit
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PPE Detection")
    parser.add_argument("--input", default=0, help="Path to input video or image, or 0 for webcam")
    parser.add_argument("--output", help="Path to save output video")
    
    args = parser.parse_args()
    
    # Check if input is a digit (webcam)
    input_src = int(args.input) if str(args.input).isdigit() else args.input
    
    model_file = os.path.join(os.path.dirname(__file__), '..', 'models', 'rf_hsv_model.pkl')
    
    run_detection(input_src, model_file, args.output)
