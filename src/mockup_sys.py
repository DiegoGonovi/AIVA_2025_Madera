## mockup_sys.py - Código del mockup para detección de defectos en madera

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from typing import List

app = FastAPI()

# --- MÓDULO 1: PREPROCESAMIENTO ---
def preprocesar_imagen(imagen: np.ndarray) -> np.ndarray:
    """Convierte la imagen a escala de grises y aplica filtro de desenfoque."""
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    suavizada = cv2.GaussianBlur(gris, (5, 5), 0)
    return suavizada

# --- MÓDULO 2: DETECCIÓN DE DEFECTOS ---
def detectar_defectos(imagen: np.ndarray) -> List[dict]:
    """Detecta nudos y grietas en la imagen de la tabla de madera y clasifica los defectos."""
    _, binarizada = cv2.threshold(imagen, 127, 255, cv2.THRESH_BINARY_INV)
    contornos, _ = cv2.findContours(binarizada, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    defectos = []
    for c in contornos:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if area > 500:  # Umbral para considerar un defecto
            # Clasificación básica por tamaño (esto puede mejorarse con IA)
            tipo = "nudo" if area < 2000 else "grieta"
            defectos.append({
                "tipo": tipo,
                "esquinas": {
                    "superior_izquierda": (x, y),
                    "superior_derecha": (x + w, y),
                    "inferior_izquierda": (x, y + h),
                    "inferior_derecha": (x + w, y + h)
                }
            })
    
    return defectos

# --- MÓDULO 3: GENERACIÓN DE FIGURAS ---
def generar_figuras(imagen: np.ndarray, defectos: List[dict]) -> List[str]:
    """Propone figuras geométricas que evitan los defectos detectados."""
    alto, ancho = imagen.shape
    figuras = []
    
    if not defectos:
        figuras.append("Rectángulo grande")
    else:
        figuras.append("Triángulos y cuadrados más pequeños")
    
    return figuras

# --- MÓDULO 4: API REST PARA INTEGRACIÓN CON JAVA ---
@app.post("/analizar-imagen/")
async def analizar_imagen(file: UploadFile = File(...)):
    """Recibe una imagen, detecta defectos y genera figuras geométricas."""
    contenido = await file.read()
    np_arr = np.frombuffer(contenido, np.uint8)
    imagen = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    
    procesada = preprocesar_imagen(imagen)
    defectos = detectar_defectos(procesada)
    figuras = generar_figuras(procesada, defectos)
    
    return {"defectos": defectos, "figuras_recomendadas": figuras}

# --- MAIN PARA PRUEBAS LOCALES ---
if __name__ == "__main__":
    import uvicorn
    print("Iniciando servidor en http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)
