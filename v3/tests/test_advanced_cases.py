import numpy as np
from unittest import TestCase
from src.mockup_sys import ImageProcessor, ShapeGenerator

class TestAdvancedCases(TestCase):
    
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