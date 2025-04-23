import numpy as np
from src.mockup_sys import ShapeGenerator

def test_shape_generation():
    # Mapa de ocupación vacío
    occupancy = np.zeros((500, 500), dtype=np.uint8)
    generator = ShapeGenerator(occupancy, (500, 500))
    
    shapes = generator.generate(catalog=[(100, 100)])
    
    assert len(shapes) > 0
    assert shapes[0] == (0, 0, 100, 100)
