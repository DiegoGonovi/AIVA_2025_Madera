import unittest
import cv2
import numpy as np

class TestEdgeCases(unittest.TestCase):
    def test_empty_image(self):
        """Manejo de imágenes vacías/corruptas"""
        with self.assertRaises(cv2.error):
            analyzer = DefectShapeAnalyzer(
                "non_existent.jpg",
                'dummy.pt',
                0.5
            )
    
    def test_high_confidence_threshold(self):
        """Prueba con umbral de confianza que no detecta nada"""
        detector = DefectDetector('dummy.pt', 1.0)
        detector.model = MagicMock(return_value=[MagicMock(boxes=[])])
        
        defects = detector.detect(np.random.rand(100,100,3))
        self.assertEqual(len(defects), 0)
