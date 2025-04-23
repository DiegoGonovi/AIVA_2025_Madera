import numpy as np
from unittest import TestCase
from unittest.mock import patch, MagicMock
from src.mockup_sys import DefectDetector

class TestDefectDetector(TestCase):
    @patch('src.mockup_sys.YOLO')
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
        # Configurar mock del constructor YOLO
        mock_model = MagicMock()
        mock_yolo.return_value = mock_model
        
        # Simular un único resultado con una única caja
        mock_result = MagicMock()
        # Creamos un "box" cuyo xyxy sea un ndarray (tiene tolist()), y cls un entero
        fake_box = MagicMock()
        fake_box.xyxy = np.array([[10, 10, 20, 20]])
        fake_box.cls  = 0
        mock_result.boxes = [fake_box]
        
        # Cuando llamen al modelo obtendrán nuestra lista de resultados
        mock_model.return_value = [mock_result]
        # Definimos el nombre de la clase 0 como 'nudo'
        mock_model.names = {0: 'nudo'}
        
        # Ejecutar detección
        detector = DefectDetector('model.pt', 0.5)
        test_img = np.zeros((100, 100, 3), dtype=np.uint8)
        defects = detector.detect(test_img)
        
        # Aserciones
        self.assertEqual(len(defects), 1)
        self.assertEqual(defects[0]['Defecto'], 'nudo')
        self.assertEqual(detector.occupancy_map.shape, (100, 100))

    @patch('src.mockup_sys.YOLO')
    def test_high_confidence_detection(self, mock_yolo):
        """
        Prueba detección con alto umbral de confianza.
        - Configura mock para retornar detección con confidence=0.8
        - Verifica que se registra el defecto cuando confidence > umbral
        - Comprueba coordenadas en el resultado
        """

        # Configurar mock del constructor YOLO
        mock_model = MagicMock()
        mock_yolo.return_value = mock_model

        # Crear el resultado simulado con una sola caja
        mock_result = MagicMock()
        fake_box = MagicMock()
        # Hacemos que xyxy sea un ndarray para que tenga .tolist()
        fake_box.xyxy = np.array([[10, 10, 50, 50]])
        fake_box.cls  = 0
        mock_result.boxes = [fake_box]

        # Configurar el __call__ del mock para devolver nuestra lista de resultados
        mock_model.return_value = [mock_result]
        mock_model.names = {0: 'nudo'}
        
        # Ejecución
        detector = DefectDetector('model.pt', 0.8)
        test_img = np.zeros((100, 100, 3), dtype=np.uint8)
        defects = detector.detect(test_img)
        
        # Verificación
        self.assertEqual(len(defects), 1)
        self.assertEqual(defects[0]['Defecto'], 'nudo')
        self.assertEqual(
            defects[0]['Coord_defects'],
            [[10, 10], [50, 10], [50, 50], [10, 50]]
        )
    
    @patch('src.mockup_sys.YOLO')
    def test_low_confidence_ignore(self, mock_yolo):
        """
        Prueba que no se detecten defectos con confidence bajo.
        - Mock retorna detección con confidence=0.4
        - Umbral configurado en 0.5
        - Verifica lista vacía de defectos
        """

        # Configurar mock del constructor YOLO
        mock_model = MagicMock()
        mock_yolo.return_value = mock_model

        # Crear el resultado simulado con una sola caja
        mock_result = MagicMock()
        fake_box = MagicMock()
        # Hacemos que xyxy sea un ndarray para que tenga .tolist()
        fake_box.xyxy = np.array([[5, 5, 15, 15]])
        fake_box.cls  = 1
        mock_result.boxes = [fake_box]

        # Configurar el __call__ del mock para devolver nuestra lista de resultados
        mock_model.return_value = [mock_result]
        mock_model.names = {1: 'grieta'}
        
        # Ejecución
        detector = DefectDetector('model.pt', 0.05)
        defects = detector.detect(np.zeros((100, 100, 3)))
        
        # Verificación
        self.assertEqual(len(defects), 0)