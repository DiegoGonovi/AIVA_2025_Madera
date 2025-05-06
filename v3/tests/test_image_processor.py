import cv2
import numpy as np
from unittest import TestCase
from src.wood_algorithm import ImageProcessor

class TestImageProcessor(TestCase):
    def test_crop_black_borders(self):
        """
        Prueba que el recorte de bordes negros funcione correctamente.
        1. Crea una imagen sintética de 100x100 con bordes negros de 10px
        2. Aplica el método de recorte
        3. Verifica que la imagen resultante tenga el tamaño correcto (80x80)
        4. Comprueba que toda el área recortada es blanca
        """
        
        test_img = np.zeros((100, 100, 3), dtype=np.uint8)
        test_img[10:90, 10:90] = 255  # Área central blanca
        
        cropped = ImageProcessor.crop_black_borders(test_img)
        
        self.assertEqual(cropped.shape, (80, 80, 3))
        self.assertTrue(np.all(cropped == 255))
    
    def test_crop_image_without_borders(self):
        """
        Prueba caso donde la imagen no tiene bordes negros.
        - Genera imagen aleatoria sin bordes negros
        - Verifica que las dimensiones no cambian
        - Comprueba integridad de los datos
        """
        # Configuración
        test_img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
        
        # Ejecución
        cropped = ImageProcessor.crop_black_borders(test_img)
        
        # Verificación
        self.assertEqual(cropped.shape, test_img.shape)
        self.assertTrue(np.array_equal(cropped, test_img))