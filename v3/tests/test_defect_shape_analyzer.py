import os
import shutil
import json
import numpy as np
import cv2
from unittest import TestCase
from unittest.mock import patch, MagicMock
from src.wood_algorithm import DefectShapeAnalyzer

class TestDefectShapeAnalyzer(TestCase):
    OUTPUT_DIR = "Results"

    def tearDown(self):
        # Limpiamos la carpeta after each test
        shutil.rmtree(self.OUTPUT_DIR, ignore_errors=True)

    @patch('cv2.imread')
    @patch('src.wood_algorithm.YOLO')
    def test_full_process(self, mock_yolo, mock_imread):
        """
        Flujo completo:
        - Mock de lectura de imagen
        - Mock de YOLO con un defecto simulado
        - process() + save_results()
        - Comprobamos estructura del dict y existencia de archivos
        """
        # 1) Mock de imread
        fake_img = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_imread.return_value = fake_img

        # 2) Mock de YOLO → creamos un resultado con UNA caja
        mock_model = MagicMock()
        mock_yolo.return_value = mock_model

        fake_box = MagicMock()
        fake_box.xyxy = np.array([[10,  10,  20,  20]])
        fake_box.cls  = 0
        fake_box.conf = 0.9  # alto para que pase el filtro interno de YOLO
        mock_result = MagicMock(boxes=[fake_box])
        mock_model.return_value = [mock_result]
        mock_model.names = {0: 'nudo'}

        # 3) Ejecutamos process()
        analyzer = DefectShapeAnalyzer('dummy.jpg', 'dummy_model.pt', confidence=0.5)
        result = analyzer.process()

        # 4) Chequeamos la estructura en memoria
        self.assertIn('defectos', result)
        self.assertIn('formas', result)
        # debería haber EXACTAMENTE un defecto
        self.assertEqual(len(result['defectos']), 1)
        self.assertEqual(result['defectos'][0]['Defecto'], 'nudo')

        # 5) Ahora grabamos a disco
        analyzer.save_results(filename='test', folder=self.OUTPUT_DIR)

        # 6) Comprobamos que los ficheros existen
        json_path = os.path.join(self.OUTPUT_DIR, 'test.json')
        img_path  = os.path.join(self.OUTPUT_DIR, 'test.png')
        self.assertTrue(os.path.exists(json_path), f"Falta {json_path}")
        self.assertTrue(os.path.exists(img_path),  f"Falta {img_path}")

        # 7) Verificamos además que el JSON por dentro tiene lo mismo
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        self.assertEqual(data, result)