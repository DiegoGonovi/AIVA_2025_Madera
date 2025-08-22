# Proyecto de Detección de Defectos en Madera 🪵

## Descripción

Este proyecto implementa un sistema de visión artificial para la detección de defectos en tablas de madera y la generación de figuras geométricas óptimas para la fabricación de juguetes.

## 📂 Estructura del Repositorio
```
AIVA_2025_Madera/
├─ v1/  # Primera versión del proyecto
|  ├─ ...
├─ v2/ # Segunda versión del proyecto
|  ├─ ...
├─ v3/ # Versión final del proyecto
├─ src/
|  |  ├─ __init__.py
|  |  ├─ wood_algorithm.py # Algoritmo v final
|  ├─ tests/
|  |  ├─ ...
|  ├─ model/
|  |  ├─ WoodenModel.pt  # Pesos del modelo entrenado
|  ├─ images/ # Imágenes para porbar el modelo
|  |  ├─ ...
|  ├─ requirements.txt # Bibliotecas necesarias
├─ images/ # 20 imágenes ejemplo para porbar el modelo
|  ├─ ...
├─ User_Interface/ # Interfaz de usuario realizada con PyQt5
|  ├─ main_interfaz.py # Ejecutar este archivo para operar con la interfaz
|  ├─ ... 
├─ .github/ # Github Actions automatizar los tests
|  ├─ workflows/
|  |  ├─ python-test.yml
```

## Características 🔧

- Detección y etiquetado de nudos y grietas en tablas de madera.

- Generación de formas geométricas que eviten defectos.

- Compatible con Java mediante una API.

- Procesamiento eficiente en menos de 2 segundos por imagen.

- Ejecutable en un portátil estándar.

## Requisitos 📋

- Java (versión mínima requerida según integración).

- Biblioteca de visión artificial (OpenCV).
  
- Biblioteca ultralytics y modelo entrenado (para realizar inferencias).

- Sistema operativo Windows/Linux/macOS.

## Instalación 🖥️

1. Descargar el repositorio:
```
git clone https://github.com/PaulaPenaGonzalez/AIVA_2025_Madera.git
```
2. Accede al repositorio descargado:
```
cd AIVA_2025_Madera
```
3. Instalar dependencias (correspondientes a la versión más reciente):
```
pip install -r v3/requirements.txt
```
4. Compilar e integrar con Java según las instrucciones en la documentación

## Uso 📸
- Ejecute el siguiente comando en el terminal (se recomienda hacerlo desde un IDE con Python operativo, como PyCharm), ajustando las rutas según corresponda. 
```
python v3/src/wood_algorithm.py --image "..." --model "..." --output "..." --show
```

### Parámetros:

- `--image "..."`:  
  Especifica la ruta de la carpeta que contiene las imágenes a procesar.

- `--model "..."`:  
  Define la ruta al modelo que se utilizará para realizar el procesamiento.

- `--output "..."`:  
  Indica la ruta en la que se guardará el resultado del procesamiento.

- `--show`:  
  Este parámetro es una opción para visualizar el resultado en la pantalla durante la ejecución del algoritmo. Si no deseas ver el resultado, omite este parámetro.

- Se creará una carpeta en la salida indicada con el nombre de ```Results/```. 
Para cada imagen, se almacenarán en este directorio dos archivos: un archivo ```.json``` que registra las coordenadas tanto de los defectos detectados como de las formas propuestas, y un archivo ```.png``` que ilustra de manera visual los resultados del análisis realizado.

## Ejecución de los Tests 🎯✅
Se ha implementado un flujo de trabajo en GitHub Actions que ejecuta automáticamente los tests correspondientes con cada commit realizado. Este sistema no solo verifica el código, sino que también genera un reporte detallado indicando cuáles pruebas han pasado exitosamente y cuáles han fallado. 
Los tests se ejecutan específicamente sobre el prototipo de la versión 3 del proyecto, cuyo código fuente se encuentra alojado en el directorio v3/src/...

## Demo 📸
Se adjunta una demostración en vídeo del proyecto, ejecutado a partir del archivo .exe disponible en la sección Releases.

https://github.com/user-attachments/assets/ae5f21b0-b6fc-4c67-8908-806f7baf12e3

## Contribución
Si deseas contribuir, por favor abre un issue o realiza un pull request con mejoras al código.

## Licencia 🤖

© 2025 **VisionDevelopers S.L**. Todos los derechos reservados.  

Este software es propiedad de **VisionDevelopers S.L**. Se concede al cliente una **licencia de uso no exclusiva**, sin derecho a redistribuir, sublicenciar o modificar el software sin autorización previa.

Para más información sobre derechos y permisos, contactar con **[license@visiondevelopers.com]**. Ver el archivo [`LICENSE`](LICENSE) para más detalles.


