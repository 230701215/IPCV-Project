import cv2
import numpy as np

def extract_hsv_histogram(image, bins=(8, 8, 8)):
    """
    Extracts a 3D HSV color histogram from the image.
    
    Args:
        image: BGR image loaded by OpenCV.
        bins: Number of bins for each channel (Hue, Saturation, Value).
        
    Returns:
        Flattened, normalized histogram feature vector.
    """
    # Convert from BGR to HSV
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Calculate the 3D histogram
    hist = cv2.calcHist([hsv_image], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
    
    # Normalize the histogram
    cv2.normalize(hist, hist)
    
    # Flatten the histogram into a 1D feature vector
    return hist.flatten()

def compute_hsv_stats(image):
    """
    Alternative feature extraction: computes mean and std dev of HSV channels.
    """
    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mean, std = cv2.meanStdDev(hsv_image)
    # Flatten to 1D arrays and concatenate
    features = np.concatenate([mean.flatten(), std.flatten()])
    return features
