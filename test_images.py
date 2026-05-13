import cv2
import os
import glob
import random
import shutil

# Import from src
from src.detect import load_model, process_frame

def main():
    model_path = os.path.join("models", "rf_hsv_model.pkl")
    model = load_model(model_path)
    
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector()) # type: ignore
    
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    
    # Let's test on demo1.jpg and a few random from the dataset
    test_images = ["SHWD_repo/demo1.jpg"]
    all_dataset_imgs = glob.glob("VOC2028/JPEGImages/*.jpg")
    if all_dataset_imgs:
        test_images.extend(random.sample(all_dataset_imgs, 3))
        
    for i, img_path in enumerate(test_images):
        if not os.path.exists(img_path):
            continue
            
        print(f"Processing {img_path}...")
        img = cv2.imread(img_path)
        if img is None:
            continue
            
        processed_img = process_frame(img, model, hog)
        
        out_path = os.path.join(output_dir, f"result_{i}.jpg")
        cv2.imwrite(out_path, processed_img)
        print(f"Saved to {out_path}")

if __name__ == "__main__":
    main()
