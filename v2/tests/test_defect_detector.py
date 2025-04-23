import unittest
from unittest.mock import MagicMock, patch
import numpy as np

class TestDefectDetector(unittest.TestCase):
    @patch('ultralytics.YOLO')
    def test_multiple_defects_detection(self, mock_yolo):
        """Valida detección de múltiples defectos con diferentes clases"""
        mock_model = MagicMock()
        mock_model.names = {0: 'rasguño', 1: 'grieta'}
        mock_model.return_value = [MagicMock(boxes=[
            MagicMock(xyxy=[[10,10,50,50]], cls=[0]),
            MagicMock(xyxy=[[100,100,150,150]], cls=[1])
        ])]
        
        detector = DefectDetector('dummy.pt', 0.3)
        detector.model = mock_model
        defects = detector.detect(np.random.rand(640,640,3))
        
        self.assertEqual(len(defects), 2)
        self.assertEqual({d['Defecto'] for d in defects}, {'rasguño', 'grieta'})

    def test_occupancy_map_margins(self):
        """Verifica que los márgenes se aplican correctamente alrededor de los defectos"""
        detector = DefectDetector('dummy.pt', 0.5)
        detector.defects = [{'Coord_defects': [[100,100], [200,100], [200,200], [100,200]]}]
        detector._create_occupancy_map(margin_bb=5)
        
        # Verifica área original + margen
        self.assertEqual(detector.occupancy_map[95,95], 1)  # Margen superior
        self.assertEqual(detector.occupancy_map[205,205], 1)  # Margen inferior
