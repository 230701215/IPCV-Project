import os
import zipfile
import xml.etree.ElementTree as ET
import cv2
import shutil

zip_path = "VOC2028.zip"
extract_dir = "VOC2028"
data_dir = "data"
hard_hats_dir = os.path.join(data_dir, "hard_hats")
no_hard_hats_dir = os.path.join(data_dir, "no_hard_hats")

def extract_zip():
    if not os.path.exists(extract_dir):
        print(f"Extracting {zip_path}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(".")
        print("Extraction complete.")

def process_data():
    print("Processing annotations and extracting bounding boxes...")
    os.makedirs(hard_hats_dir, exist_ok=True)
    os.makedirs(no_hard_hats_dir, exist_ok=True)
    
    annotations_dir = os.path.join(extract_dir, "Annotations")
    images_dir = os.path.join(extract_dir, "JPEGImages")
    
    if not os.path.exists(annotations_dir) or not os.path.exists(images_dir):
        print("Error: Could not find Annotations or JPEGImages directories.")
        return

    count_hat = 0
    count_person = 0

    for xml_file in os.listdir(annotations_dir):
        if not xml_file.endswith(".xml"):
            continue
            
        tree = ET.parse(os.path.join(annotations_dir, xml_file))
        root = tree.getroot()
        
        filename_node = root.find("filename")
        if filename_node is None or filename_node.text is None:
            continue
            
        filename = filename_node.text
        img_path = os.path.join(images_dir, filename)
        
        if not os.path.exists(img_path):
            continue
            
        img = cv2.imread(img_path)
        if img is None:
            continue
            
        for obj in root.findall("object"):
            name_node = obj.find("name")
            if name_node is None or name_node.text is None:
                continue
            name = name_node.text
            
            bndbox = obj.find("bndbox")
            if bndbox is None:
                continue
                
            xmin_node = bndbox.find("xmin")
            ymin_node = bndbox.find("ymin")
            xmax_node = bndbox.find("xmax")
            ymax_node = bndbox.find("ymax")
            
            if xmin_node is None or ymin_node is None or xmax_node is None or ymax_node is None:
                continue
            if xmin_node.text is None or ymin_node.text is None or xmax_node.text is None or ymax_node.text is None:
                continue
                
            xmin = int(float(xmin_node.text))
            ymin = int(float(ymin_node.text))
            xmax = int(float(xmax_node.text))
            ymax = int(float(ymax_node.text))
            
            # Ensure within bounds
            xmin = max(0, xmin)
            ymin = max(0, ymin)
            xmax = min(img.shape[1], xmax)
            ymax = min(img.shape[0], ymax)
            
            if xmax <= xmin or ymax <= ymin:
                continue
                
            crop = img[ymin:ymax, xmin:xmax]
            
            if name == "hat":
                save_path = os.path.join(hard_hats_dir, f"hat_{count_hat}.jpg")
                cv2.imwrite(save_path, crop)
                count_hat += 1
            elif name == "person": # person in this dataset means person without hat (head)
                save_path = os.path.join(no_hard_hats_dir, f"person_{count_person}.jpg")
                cv2.imwrite(save_path, crop)
                count_person += 1
                
    print(f"Extracted {count_hat} hard hat images.")
    print(f"Extracted {count_person} no hard hat images.")

if __name__ == "__main__":
    extract_zip()
    process_data()
