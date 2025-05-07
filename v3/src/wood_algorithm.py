#python wood_algorithm.py --image "..." --model "..." --output "..." --show
import numpy as np
import json
import os
from ultralytics import YOLO
import cv2
import random
import argparse
import sys
import glob

class ImageProcessor:
    @staticmethod
    def crop_black_borders(image):
        """Recorta los bordes negros usando umbralización de Otsu"""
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
                cv2.rectangle(self.image, (x1, y1), (x2, y2), (0, 0, 255), 2)

        return self.defects


class ShapeGenerator:
    def __init__(self, occupancy_map, image_size):
        self.occupancy_map = occupancy_map
        self.height, self.width = image_size
        self.shapes = []

    def generate(self, margin=7, catalog=None):
        catalog = catalog or [
            (400, 400), (400, 300), (350, 350), (300, 200),
            (200, 200), (200, 100), (150, 100),
            (100, 100), (100, 50), (80, 60), (60, 40), (50, 30)
        ]

        for shape_w, shape_h in catalog:
            max_y = self.height - shape_h - margin
            max_x = self.width - shape_w - margin
            if max_x < 0 or max_y < 0:
                continue

            for y in range(margin, max_y + 1, 10):
                for x in range(margin, max_x + 1, 10):
                    y_start = max(0, y - margin)
                    y_end = min(self.height, y + shape_h + margin)
                    x_start = max(0, x - margin)
                    x_end = min(self.width, x + shape_w + margin)

                    if np.sum(self.occupancy_map[y_start:y_end, x_start:x_end]) == 0:
                        self.shapes.append((x, y, shape_w, shape_h))
                        self.occupancy_map[y:y + shape_h, x:x + shape_w] = 1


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
        crack_defects = self.detect_cracks_by_intensity(self.image)

        # Construir diccionario final
        all_defects = defects + crack_defects
        self.final_dict['defectos'] = all_defects
        self.final_dict['formas'] = []

        occupancy_map = self.create_occupancy_map(all_defects)

        # Generación de formas
        self.shape_generator = ShapeGenerator(
            occupancy_map,
            self.image.shape[:2]
        )
        shapes = self.shape_generator.generate()

        for shape in shapes:
            x, y, w, h = shape

            r = random.random()

            if w == h and r < 0.1:
                # 10% de los cuadrados → círculos
                tipo = "círculo"
                figura = {
                    'tipo': tipo,
                    'dimensiones': f"r={w // 2}",
                    'centro': [x + w // 2, y + h // 2],
                    'radio': w // 2
                }
                self.final_dict['formas'].append(figura)

            elif r < 0.4:
                # 30% de los rectángulos → dos triángulos
                tipo = "triángulo"

                tri1 = {
                    'tipo': tipo,
                    'dimensiones': f"{w}x{h}",
                    'Coord_shape': [
                        [x, y],  # superior izquierda
                        [x + w, y],  # superior derecha
                        [x + w, y + h]  # inferior derecha
                    ]
                }

                tri2 = {
                    'tipo': tipo,
                    'dimensiones': f"{w}x{h}",
                    'Coord_shape': [
                        [x, y],  # superior izquierda
                        [x, y + h],  # inferior izquierda
                        [x + w, y + h]  # inferior derecha
                    ]
                }

                self.final_dict['formas'].extend([tri1, tri2])

            else:
                # El resto: rectángulos o cuadrados
                tipo = "cuadrado" if w == h else "rectángulo"
                figura = {
                    'tipo': tipo,
                    'dimensiones': f"{w}x{h}",
                    'Coord_shape': [
                        [x, y],
                        [x + w, y],
                        [x + w, y + h],
                        [x, y + h]
                    ]
                }
                self.final_dict['formas'].append(figura)

        return self.final_dict

    def remove_overlaps(self, defects, iou_threshold=0.4):
        boxes = []
        for d in defects:
            x1, y1 = d["Coord_defects"][0]
            x2, y2 = d["Coord_defects"][2]
            boxes.append((x1, y1, x2, y2))

        indices_to_keep = []
        used = [False] * len(boxes)

        for i in range(len(boxes)):
            if used[i]:
                continue
            x1_i, y1_i, x2_i, y2_i = boxes[i]
            area_i = (x2_i - x1_i) * (y2_i - y1_i)
            keep = True

            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                x1_j, y1_j, x2_j, y2_j = boxes[j]
                area_j = (x2_j - x1_j) * (y2_j - y1_j)

                xx1 = max(x1_i, x1_j)
                yy1 = max(y1_i, y1_j)
                xx2 = min(x2_i, x2_j)
                yy2 = min(y2_i, y2_j)
                inter_w = max(0, xx2 - xx1)
                inter_h = max(0, yy2 - yy1)
                inter_area = inter_w * inter_h

                union_area = area_i + area_j - inter_area
                iou = inter_area / union_area if union_area != 0 else 0

                if iou > iou_threshold:
                    if area_i < area_j:
                        keep = False
                    else:
                        used[j] = True

            if keep:
                indices_to_keep.append(i)

        return [defects[i] for i in indices_to_keep]

    def detect_cracks_by_intensity(self, image, min_area=200, filter_by_contrast=True, contrast_margin=5):
        defects = []
        border_pct = 0.1
        height_image, width_image = image.shape[:2]

        border_h = int(height_image * border_pct)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        thresh = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV,
            blockSize=15,
            C=10
        )

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            center_y = y + h / 2
            # Sólo dentro de top-10% o bottom-10%
            if not (center_y < border_h or center_y > (height_image - border_h)):
                continue
            aspect_ratio = float(w) / h if h != 0 else 0

            if aspect_ratio < 0.2 or aspect_ratio > 6.0:
                if filter_by_contrast:
                    roi = gray[y:y + h, x:x + w]
                    roi_mean = np.mean(roi)

                    margin = 10
                    y1 = max(0, y - margin)
                    y2 = min(gray.shape[0], y + h + margin)
                    x1 = max(0, x - margin)
                    x2 = min(gray.shape[1], x + w + margin)
                    context = gray[y1:y2, x1:x2]
                    context_mean = np.mean(context)

                    if roi_mean > context_mean - contrast_margin:
                        continue

                defects.append({
                    "Defecto": "grieta_clásica",
                    "Coord_defects": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
                })

                cv2.rectangle(self.image, (x, y), (x + w, y + h), (255, 0, 0), 2)  # Azul para grietas clásicas

        return self.remove_overlaps(defects, iou_threshold=0.4)

    def create_occupancy_map(self, defects):
        """
        Crea un mapa de ocupación binario a partir de una lista de defectos.
        """
        height, width = self.image.shape[:2]
        occupancy_map = np.zeros((height, width), dtype=np.uint8)

        for defect in defects:
            x1, y1 = defect["Coord_defects"][0]
            x2, y2 = defect["Coord_defects"][2]
            occupancy_map[y1:y2, x1:x2] = 1

        return occupancy_map

    def visualize(self, show_plot = False):
        # Dibujar formas en la imagen
        for shape in self.final_dict['formas']:
            tipo = shape.get('tipo', 'rectángulo')  # Fallback si no hay tipo

            if tipo == "triángulo":
                pts = np.array(shape['Coord_shape'], np.int32)
                cv2.polylines(self.image, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

            elif tipo == "círculo":
                centro = tuple(shape['centro'])
                radio = shape['radio']
                cv2.circle(self.image, centro, radio, (0, 255, 0), 2)

            elif tipo in ["cuadrado", "rectángulo"]:
                coords = shape['Coord_shape']
                x1, y1 = coords[0]
                x2, y2 = coords[2]
                color = (0, 255, 0) if tipo == "cuadrado" else (0, 255, 0)
                cv2.rectangle(self.image, (x1, y1), (x2, y2), color, 2)

        if show_plot:
            cv2.imshow('Resulting generated figures:', self.image)
            cv2.waitKey(0) & 0xFF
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

        cv2.imwrite(filepath_img, self.image)
        print(f"Resultados guardados en: {folder}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detector de defectos y generador de formas")
    parser.add_argument("--image", required=True, help="Ruta de la imagen de entrada")
    parser.add_argument("--model", required=True, help="Ruta al modelo YOLO entrenado")
    parser.add_argument("--output", required=True, help="Ruta del archivo JSON de salida")
    parser.add_argument("--show", action="store_true",
                        help="Si se incluye, muestra la imagen con las figuras generadas")
    args = parser.parse_args()

    args = parser.parse_args()
    image_path = args.image
    model_path = args.model
    output_path = args.output
    show_images = args.show

    if not os.path.isdir(image_path):
        print(f"Error: la carpeta de imágenes «{image_path}» no existe.", file=sys.stderr)
        sys.exit(1)

    if not os.path.isfile(model_path):
        print(f"Error: el modelo «{model_path}» no existe o no es un fichero.", file=sys.stderr)
        sys.exit(1)

    try:
        os.makedirs(output_path, exist_ok=True)
    except Exception as e:
        print(f"Error al crear la carpeta de salida «{output_path}»: {e}", file=sys.stderr)
        sys.exit(1)

    for img_file in sorted(glob.glob(os.path.join(image_path, "*.*"))):
        name = os.path.splitext(os.path.basename(img_file))[0]
        analyzer = DefectShapeAnalyzer(
            image_path=img_file,
            model_path=model_path,
            confidence=0.2
        )
        result = analyzer.process()
        analyzer.visualize(show_images)

        # Guardar con un nombre único
        analyzer.save_results(filename=f'result_{name}', folder=output_path)



