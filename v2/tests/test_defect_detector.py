from unittest import TestCase
from unittest.mock import patch, MagicMock
import numpy as np
from src.mockup_sys import DefectDetector

class TestDefectDetector(TestCase):
    @patch('src.mockup_sys.YOLO')
    def test_detect_defects(self, mock_yolo):
        # Configurar mock del modelo YOLO
        mock_model = MagicMock()
        mock_yolo.return_value = mock_model
        
        # Simular un resultado con un defecto
        mock_result = MagicMock()
        # Crear un mock para la caja del defecto
        mock_box = MagicMock()
        # Configurar xyxy para que sea una lista de tensores simulados
        mock_tensor = MagicMock()
        mock_tensor.tolist.return_value = [10, 10, 20, 20]
        mock_box.xyxy = [mock_tensor]
        mock_box.cls = [0]  # Simular la clase del defecto
        
        mock_result.boxes = [mock_box]
        mock_model.return_value = [mock_result]
        mock_model.names = {0: 'nudo'}  # Configurar nombres de clases
        
        # Probar detección
        detector = DefectDetector('model.pt', 0.5)
        test_img = np.zeros((100, 100, 3), dtype=np.uint8)
        defects = detector.detect(test_img)
        
        # Verificaciones
        self.assertEqual(len(defects), 1)
        self.assertEqual(defects[0]['Defecto'], 'nudo')
        self.assertEqual(detector.occupancy_map.shape, (100, 100))