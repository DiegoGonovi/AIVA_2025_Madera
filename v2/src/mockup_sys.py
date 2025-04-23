import numpy as np
import json
import os
from ultralytics import YOLO
import cv2


class ImageProcessor:
    @staticmethod
    def crop_black_borders(image):
        # Recorta los bordes negros usando umbralización de Otsu
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return image
        max_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(max_contour)
        return image[y:y + h, x:x + w]


class DefectDetector:
    def __init__(self, model_path, confidence_threshold):
        self.model = YOLO(model_path)
        self.confidence = confidence_threshold
        self.defects = []
        self.image = None
        self.occupancy_map = None

    def detect(self, image):
        self.image = image
        results = self.model(source=image, conf=self.confidence, save=False, device='cpu')

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                class_name = self.model.names[int(box.cls)]
                self.defects.append({
                    "Defecto": class_name,
                    "Coord_defects": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                })
                cv2.rectangle(self.image, (x1, y1), (x2, y2), (0, 255, 0), 2)

        self._create_occupancy_map()
        return self.defects

    def _create_occupancy_map(self, margin_bb=3, margin=3):
        height, width = self.image.shape[:2]
        self.occupancy_map = np.zeros((height, width), dtype=np.uint8)
        for defect in self.defects:
            coords = defect["Coord_defects"]
            x1, y1 = coords[0]
            x2, y2 = coords[2]

            # Expandir caja del defecto según margen, sin salirse de la imagen
            y_start = max(0, y1 - margin_bb)
            y_end = min(height, y2 + margin_bb)
            x_start = max(0, x1 - margin_bb)
            x_end = min(width, x2 + margin_bb)

            # Marcar como ocupado el defecto + margen
            self.occupancy_map[y_start:y_end, x_start:x_end] = 1
            self.occupancy_map[y1:y2, x1:x2] = 1

        # Reservar borde perimetral para margen
        # Top
        self.occupancy_map[0:margin, :] = 1
        # Bottom
        self.occupancy_map[height - margin:height, :] = 1
        #cv2.imshow('margen', self.occupancy_map*255)


class ShapeGenerator:
    def __init__(self, occupancy_map, image_size):
        self.occupancy_map = occupancy_map
        self.height, self.width = image_size
        self.shapes = []

    def generate(self, catalog=None):
        catalog = catalog or [(400, 400), (350, 350), (300, 300), (200, 200),
                              (100, 100), (80, 80), (50, 50), (30, 30)]

        for shape_w, shape_h in catalog:
            max_y = self.height - shape_h
            max_x = self.width - shape_w
            if max_x < 0 or max_y < 0:
                continue

            for y in range(0, max_y + 1):
                for x in range(0, max_x + 1):
                    y_start = max(0, y)
                    y_end = min(self.height, y + shape_h)
                    x_start = max(0, x)
                    x_end = min(self.width, x + shape_w)

                    if np.sum(self.occupancy_map[y_start:y_end, x_start:x_end]) == 0:
                        self.shapes.append((x, y, shape_w, shape_h))
                        self.occupancy_map[y:y + shape_h, x:x + shape_w] = 1
                        break

        return self.shapes


class DefectShapeAnalyzer:
    def __init__(self, image_path, model_path, confidence):
        self.image = ImageProcessor.crop_black_borders(cv2.imread(image_path))
        self.detector = DefectDetector(model_path, confidence)
        self.shape_generator = None
        self.final_dict = {}

    def process(self):
        # Detección de defectos
        defects = self.detector.detect(self.image)

        # Generación de formas
        self.shape_generator = ShapeGenerator(
            self.detector.occupancy_map,
            self.image.shape[:2]
        )
        shapes = self.shape_generator.generate()

        # Construir diccionario final
        self.final_dict['defectos'] = defects
        self.final_dict['formas'] = []

        for shape in shapes:
            x, y, w, h = shape
            self.final_dict['formas'].append({
                'cuadrado': f"{w}x{h}",
                'Coord_shape': [
                    [x, y],
                    [x + w, y],
                    [x + w, y + h],
                    [x, y + h]
                ]
            })

        return self.final_dict

    def visualize(self):
        # Dibujar formas en la imagen
        for shape in self.final_dict['formas']:
            coords = shape['Coord_shape']
            x1, y1 = coords[0]
            x2, y2 = coords[2]
            cv2.rectangle(self.image, (x1, y1), (x2, y2), (0, 0, 255), 2)

        cv2.imshow('Result', self.image)
        cv2.waitKey(1)
        cv2.destroyAllWindows()

    def save_results(self, filename, folder="Results"):
        # Crear la carpeta si no existe
        if not os.path.exists(folder):
            os.makedirs(folder)

        # Ruta completa del archivo
        filepath = os.path.join(folder, f"{filename}.json")
        filepath_img = os.path.join(folder, f"{filename}.png")

        # Guardar el archivo
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.final_dict, f, indent=4, ensure_ascii=False)

        # Guarda imagen
        cv2.imwrite(filepath_img, self.image)

        print(f"Resultados guardados en: {filepath}")


if __name__ == "__main__":
    root_path = '../datasets/newmodel/test/images/'
    lst_root = os.listdir(root_path)
    for file in lst_root:
        name = file.split('.')[0]
        analyzer = DefectShapeAnalyzer(
            image_path=os.path.join(root_path, file),
            model_path='../YOLO_train2/weights/best.pt',
            confidence=0.1
        )
        result = analyzer.process()
        analyzer.visualize()
        analyzer.save_results(filename=f'result_{name}')