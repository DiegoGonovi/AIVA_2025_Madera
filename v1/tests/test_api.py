## Test for the API of the system mockup

from unittest import TestCase
from fastapi.testclient import TestClient
from src.mockup_sistema import app

client = TestClient(app)

class TestAPI(TestCase):
    def test_subida_imagen(self):
        """
        Comprueba que la API devuelve una respuesta válida al subir una imagen.
        """
        with open("tests/sample_image.jpg", "rb") as image:
            response = client.post("/analizar-imagen/", files={"file": image})
        
        self.assertEqual(response.status_code, 200)
        self.assertIn("defectos", response.json())
        self.assertIn("figuras_recomendadas", response.json())
