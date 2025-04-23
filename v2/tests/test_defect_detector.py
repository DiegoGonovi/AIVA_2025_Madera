import numpy as np
import ultralytics
from unittest import TestCase
from unittest.mock import patch, MagicMock
from src.mockup_sys import DefectDetector

class TestDefectDetector(TestCase):
    @patch('ultralytics.YOLO')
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

    def test_high_confidence_detection(self, mock_yolo):
        """
        Prueba detección con alto umbral de confianza.
        - Configura mock para retornar detección con confidence=0.8
        - Verifica que se registra el defecto cuando confidence > umbral
        - Comprueba coordenadas en el resultado
        """
        # Mock setup
        mock_model = MagicMock()
        mock_yolo.return_value = mock_model
        mock_result = MagicMock()
        mock_result.boxes = [MagicMock(xyxy=[[10, 10, 50, 50]], cls=[0], conf=[0.9])]
        mock_model.return_value = [mock_result]
        mock_model.names = {0: 'crack'}
        
        # Ejecución
        detector = DefectDetector('model.pt', 0.8)
        defects = detector.detect(np.zeros((100, 100, 3)))
        
        # Verificación
        self.assertEqual(len(defects), 1)
        self.assertEqual(defects[0]['Coord_defects'], [[10, 10], [50, 10], [50, 50], [10, 50]])

    @patch('ultralytics.YOLO')
    def test_low_confidence_ignore(self, mock_yolo):
        """
        Prueba que no se detecten defectos con confidence bajo.
        - Mock retorna detección con confidence=0.4
        - Umbral configurado en 0.5
        - Verifica lista vacía de defectos
        """
        # Mock setup
        mock_model = MagicMock()
        mock_yolo.return_value = mock_model
        mock_model.return_value = [MagicMock(boxes=[MagicMock(conf=[0.4])])]
        
        # Ejecución
        detector = DefectDetector('model.pt', 0.5)
        defects = detector.detect(np.zeros((100, 100, 3)))
        
        # Verificación
        self.assertEqual(len(defects), 0)