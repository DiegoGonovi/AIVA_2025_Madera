import cv2
import numpy as np
from src.mockup_sys import ImageProcessor

def test_crop_black_borders():
    # Crear imagen de prueba con bordes negros
    test_img = np.zeros((100, 100, 3), dtype=np.uint8)
    test_img[10:90, 10:90] = [255, 255, 255]  # Área central blanca
    
    cropped = ImageProcessor.crop_black_borders(test_img)
    
    assert cropped.shape == (80, 80, 3)
    assert np.all(cropped == 255)
