import os
import numpy as np
import ultralytics
from unittest import TestCase
from unittest.mock import patch, MagicMock
from src.mockup_sys import DefectShapeAnalyzer

class TestDefectShapeAnalyzer(TestCase):
    @patch('cv2.imread')
    @patch('ultralytics.YOLO')
    def test_full_process(self, mock_yolo, mock_imread):
        """
        Prueba de integración completa del flujo:
        1. Mock de la lectura de imagen
        2. Mock del modelo YOLO
        3. Ejecuta todo el proceso (detección + generación)
        4. Verifica:
           - Estructura del resultado JSON
           - Creación de archivos de salida
        5. Limpieza automática de archivos (en tearDown)
        """
        # Configurar mocks
        mock_imread.return_value = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_model = MagicMock()
        mock_yolo.return_value = mock_model
        
        # Ejecutar proceso
        analyzer = DefectShapeAnalyzer('test.jpg', 'fake_model.pt', 0.5)
        result = analyzer.process()
        
        # Verificar resultados
        self.assertIn('defectos', result)
        self.assertIn('formas', result)
        self.assertTrue(os.path.exists('Results/result_test.json'))

    def tearDown(self):
        """
        Limpieza post-test: Elimina todos los archivos generados
        y el directorio Results
        """
        if os.path.exists('Results'):
            for f in os.listdir('Results'):
                os.remove(os.path.join('Results', f))
            os.rmdir('Results')

    def test_output_structure(self, mock_yolo, mock_imread):
        """
        Prueba la estructura del diccionario de salida.
        - Verifica existencia de claves 'defectos' y 'formas'
        - Comprueba formato de coordenadas
        - Valida tipos de datos
        """
        # Mock setup
        mock_imread.return_value = np.zeros((512, 512, 3))
        mock_model = MagicMock()
        mock_model.return_value = [MagicMock(boxes=[MagicMock(xyxy=[[10,10,20,20]], cls=[0])])]
        mock_yolo.return_value = mock_model
        
        # Ejecución
        analyzer = DefectShapeAnalyzer('test.jpg', 'model.pt', 0.1)
        result = analyzer.process()
        
        # Verificación
        self.assertIsInstance(result['Defecto'], list)
        self.assertIsInstance(result['formas'][0]['Coord_shape'], list)
        self.assertEqual(len(result['formas'][0]['Coord_shape']), 4)