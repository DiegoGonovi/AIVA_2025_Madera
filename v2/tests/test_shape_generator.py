import unittest
import numpy as np

class TestShapeGenerator(unittest.TestCase):
    def test_priority_placement(self):
        """Verifica que las formas más grandes se colocan primero"""
        occupancy = np.zeros((1000, 1000))
        generator = ShapeGenerator(occupancy, (1000, 1000))
        catalog = [(500, 500), (300, 300), (100, 100)]
        shapes = generator.generate(catalog)
        
        # Debe haber 4 formas grandes (2x2 grid)
        large_shapes = [s for s in shapes if s[2] == 500]
        self.assertEqual(len(large_shapes), 4)

    def test_avoid_occupied_zones(self):
        """Prueba que no se coloquen formas en áreas ocupadas"""
        occupancy = np.ones((500, 500))
        occupancy[200:300, 200:300] = 0  # Zona libre de 100x100
        generator = ShapeGenerator(occupancy, (500, 500))
        shapes = generator.generate([(100, 100)])
        
        self.assertEqual(shapes, [(200, 200, 100, 100)])
