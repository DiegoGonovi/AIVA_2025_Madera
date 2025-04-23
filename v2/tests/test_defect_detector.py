import numpy as np
from unittest import TestCase
from unittest.mock import patch, MagicMock
from src.mockup_sys import DefectDetector

class TestDefectDetector(TestCase):
    @patch('src.mockup_sys.YOLO', autospec=True)
    def test_detect_defects(self, mock_yolo):
        """
        Prueba la detección de defectos con mock del modelo YOLO.
        1. Simula el modelo YOLO con un defecto falso (box de 10x10px)
        2. Crea una imagen de prueba vacía
        3. Ejecuta la detección
        4. Verifica:
           - Número de defectos detectados
           - Nombre del defecto
           - Tamaño del mapa de ocupación
        """
        # Configurar mock
        mock_model = MagicMock()
        mock_yolo.return_value = mock_model
        
        # Simular resultado
        mock_result = MagicMock()
        mock_result.boxes = [MagicMock(xyxy=[[10, 10, 20, 20]], cls=[0])]
        mock_model.return_value = [mock_result]
        mock_model.names = {0: 'nudo'}
        
        # Probar detección
        detector = DefectDetector('model.pt', 0.5)
        test_img = np.zeros((100, 100, 3), dtype=np.uint8)
        defects = detector.detect(test_img)
        
        # Aserciones
        self.assertEqual(len(defects), 1)
        self.assertEqual(defects[0]['Defecto'], 'nudo')
        self.assertEqual(detector.occupancy_map.shape, (100, 100))
