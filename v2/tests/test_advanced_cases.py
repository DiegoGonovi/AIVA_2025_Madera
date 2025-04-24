import numpy as np
from unittest import TestCase
from src.mockup_sys import ImageProcessor, ShapeGenerator

class TestAdvancedCases(TestCase):
    def test_corrupted_image_handling(self):
        """
        Prueba manejo de imágenes corruptas/campos no válidos.
        - Entrada: Array vacío (simula imagen corrupta)
        - Verifica que no genera excepción
        - Comprueba que devuelve array vacío
        """
        # Ejecución
        result = ImageProcessor.crop_black_borders(np.array([]))
        
        # Verificación
        self.assertEqual(result.size, 0)

    def test_full_occupancy_scenario(self):
        """
        Prueba escenario donde toda el área está ocupada.
        - Mapa de ocupación completamente lleno
        - Verifica que no se generan formas
        """
        # Configuración
        occupancy = np.ones((100, 100))
        
        # Ejecución
        generator = ShapeGenerator(occupancy, (100, 100))
        shapes = generator.generate()
        
        # Verificación
        self.assertEqual(len(shapes), 0)