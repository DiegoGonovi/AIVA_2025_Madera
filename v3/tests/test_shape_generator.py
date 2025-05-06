import numpy as np
from unittest import TestCase
from src.wood_algorithm import ShapeGenerator

class TestShapeGenerator(TestCase):
    def test_shape_generation(self):
        """
        Prueba la generación de formas evitando áreas ocupadas.
        1. Crea mapa de ocupación con margen superior de 3px
        2. Intenta generar formas de 10x10px
        3. Verifica:
           - Que se genera al menos una forma
           - Que la primera forma no invade el área ocupada
        """
        occupancy = np.zeros((100, 100), dtype=np.uint8)
        occupancy[0:3, :] = 1  # Zona ocupada
        
        generator = ShapeGenerator(occupancy, (100, 100))
        shapes = generator.generate(catalog=[(10, 10)])
        
        self.assertTrue(len(shapes) > 0)
        x, y, w, h = shapes[0]
        self.assertGreaterEqual(y, 3)  # Debe empezar después del margen