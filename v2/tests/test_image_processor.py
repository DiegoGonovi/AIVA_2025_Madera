import cv2
import numpy as np
import unittest

class TestImageProcessor(unittest.TestCase):
    def test_full_black_image(self):
        """Prueba que imágenes completamente negras devuelvan tamaño 0x0"""
        black_image = np.zeros((500, 500, 3), dtype=np.uint8)
        cropped = ImageProcessor.crop_black_borders(black_image)
        self.assertEqual(cropped.shape[:2], (0, 0))

    def test_partial_black_borders(self):
        """Verifica recorte correcto en imágenes con bordes desiguales"""
        test_image = np.ones((300, 400, 3), dtype=np.uint8) * 255
        test_image[50:250, 100:300] = 0  # Añade área central negra
        cropped = ImageProcessor.crop_black_borders(test_image)
        self.assertEqual(cropped.shape, (200, 200, 3))  # 250-50=200, 300-100=200

    def test_no_black_borders(self):
        """Asegura que imágenes sin bordes negros no se modifiquen"""
        original = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
        cropped = ImageProcessor.crop_black_borders(original)
        np.testing.assert_array_equal(original, cropped)
