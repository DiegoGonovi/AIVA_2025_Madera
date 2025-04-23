import unittest
import tempfile
import cv2
import json
import os

class TestIntegration(unittest.TestCase):
    def test_end_to_end_processing(self):
        """Prueba completa desde imagen hasta generación de resultados"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            # Crea imagen de prueba
            img_path = os.path.join(tmp_dir, "test.jpg")
            cv2.imwrite(img_path, np.random.randint(0,255,(1000,1000,3), dtype=np.uint8))
            
            # Procesamiento completo
            analyzer = DefectShapeAnalyzer(
                img_path,
                'dummy_model.pt',
                confidence=0.1
            )
            result = analyzer.process()
            analyzer.save_results("integration_test", tmp_dir)
            
            # Verifica archivos generados
            self.assertTrue(os.path.exists(os.path.join(tmp_dir, "integration_test.json")))
            self.assertTrue(os.path.exists(os.path.join(tmp_dir, "integration_test.png")))
            
            # Verifica estructura del JSON
            with open(os.path.join(tmp_dir, "integration_test.json")) as f:
                data = json.load(f)
                self.assertIn("defectos", data)
                self.assertIn("formas", data)
