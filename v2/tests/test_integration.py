import os
import cv2
import numpy as np
import ultralytics
from unittest import TestCase
from unittest.mock import patch, MagicMock
from src.mockup_sys import DefectShapeAnalyzer

class TestIntegration(TestCase):
    @patch('cv2.imread')
    @patch('ultralytics.YOLO')
    @patch('cv2.imwrite')
    def test_full_pipeline(self, mock_imwrite, mock_yolo, mock_imread):
        """
        Prueba integración completa de extremo a extremo.
        - Mock de lectura/escritura de imagen
        - Simulación de detección de defectos
        - Verificación de archivos generados
        - Comprobación de llamadas a funciones críticas
        """
        # Mock setup
        mock_imread.return_value = np.zeros((1024, 1024, 3), dtype=np.uint8))
        mock_model = MagicMock()
        mock_model.return_value = [MagicMock(boxes=[])]
        mock_yolo.return_value = mock_model
        
        # Ejecución
        analyzer = DefectShapeAnalyzer('input.jpg', 'model.pt', 0.5)
        analyzer.process()
        analyzer.save_results('output')
        
        # Verificación
        mock_imwrite.assert_called_once()
        self.assertTrue(os.path.exists('Results/output.json'))