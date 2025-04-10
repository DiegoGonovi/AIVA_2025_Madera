## Tests for the system mockup

from unittest import TestCase
from src.mockup_sistema import preprocesar_imagen, detectar_defectos, generar_figuras
import numpy as np
import cv2

class TestPreprocesamiento(TestCase):
    def test_preprocesar_imagen(self):
        """
        Comprueba que la imagen preprocesada tiene el tamaño correcto y es en escala de grises.
        """
        imagen = np.ones((100, 100, 3), dtype=np.uint8) * 255  # Imagen blanca
        salida = preprocesar_imagen(imagen)
        self.assertEqual(salida.shape, (100, 100))

class TestDeteccionDefectos(TestCase):
    def test_detectar_defectos(self):
        """
        Comprueba que se detectan defectos correctamente.
        """
        imagen = np.zeros((100, 100), dtype=np.uint8)
        cv2.rectangle(imagen, (30, 30), (60, 60), 255, -1)  # Defecto simulado
        defectos = detectar_defectos(imagen)
        self.assertGreater(len(defectos), 0)
        self.assertIn("tipo", defectos[0])
        self.assertIn("esquinas", defectos[0])

class TestGeneracionFiguras(TestCase):
    def test_generar_figuras(self):
        """
        Comprueba que se generan figuras geométricas adecuadas.
        """
        imagen = np.zeros((100, 100), dtype=np.uint8)
        defectos = [{"tipo": "nudo", "esquinas": {"superior_izquierda": (10,10), "superior_derecha": (20,10), "inferior_izquierda": (10,20), "inferior_derecha": (20,20)}}]
        figuras = generar_figuras(imagen, defectos)
        self.assertGreater(len(figuras), 0)
