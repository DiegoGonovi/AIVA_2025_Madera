# defect_gui.py
import sys
import os
import glob

from PyQt5 import uic
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QFileDialog, QMessageBox
)
from PyQt5.QtCore import QThread, pyqtSignal

from PyQt5.QtGui import QPixmap, QIcon

# -----------------------------------------------------------------------------
# Intenta primero la ruta de tu proyecto; si falla, recurre al .py local.
try:
    from Code.Aplicacion.wood_algorithm import DefectShapeAnalyzer
except ImportError:
    from wood_algorithm import DefectShapeAnalyzer


if getattr(sys, "frozen", False):          # cuando sea un .exe
    BASE_PATH = sys._MEIPASS              # carpeta temporal de PyInstaller
else:                                      # cuando lo ejecutes como .py
    BASE_PATH = os.path.dirname(__file__)

UI_FILE    = os.path.join(BASE_PATH, "defect_gui.ui")
MODEL_FILE = os.path.join(BASE_PATH, "wood_beights.pt")
ICON_FILE  = os.path.join(BASE_PATH, "info.png")
WARNING_ICON = os.path.join(BASE_PATH, "warning.png")


# ================================  Worker  ===================================
class Worker(QThread):
    progress = pyqtSignal(int)   # 0‑100
    message  = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, image_dir, output_dir, show_images):
        super().__init__()
        self.image_dir   = image_dir
        self.output_dir  = output_dir
        self.show_images = show_images
        self._abort      = False

    # -------------------------------------------------------------------------
    def run(self):
        images = sorted(glob.glob(os.path.join(self.image_dir, "*.*")))
        total  = len(images)

        if total == 0:
            self.message.emit("⚠  No se encontraron imágenes en la carpeta.")
            self.finished.emit()
            return

        os.makedirs(self.output_dir, exist_ok=True)

        for idx, img_file in enumerate(images, 1):
            if self._abort:
                self.message.emit("⚠  Procesamiento cancelado.")
                break

            name = os.path.splitext(os.path.basename(img_file))[0]

            try:
                analyzer = DefectShapeAnalyzer(
                    image_path=img_file,
                    model_path=MODEL_FILE,
                    confidence=0.2
                )
                analyzer.process()
                analyzer.visualize(show_plot=self.show_images)
                analyzer.save_results(
                    filename=f"result_{name}",
                    folder=self.output_dir
                )
            except Exception as e:
                msg = QMessageBox(self)
                msg.setWindowTitle("Error Images")
                msg.setText("An error occurred while processing images.")
                msg.setStyleSheet("color:black; background:white")
                msg.setStandardButtons(QMessageBox.Ok)

                button_ok = msg.button(QMessageBox.Ok)
                button_ok.setStyleSheet("background-color:silver")

                custom_icon = QPixmap(WARNING_ICON)
                msg.setIconPixmap(custom_icon)
                msg.exec_()

            self.progress.emit(int(idx * 100 / total))

        self.finished.emit()

    # -------------------------------------------------------------------------
    def abort(self):
        self._abort = True


# ==============================  MainWindow  =================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        uic.loadUi(UI_FILE, self)    # ← carga tu .ui
        self.Browse.clicked.connect(self.browse_images)
        self.Browse_out.clicked.connect(self.browse_output)  # ← NUEVO
        self.pushButton_2.clicked.connect(self.start_processing)
        self.progressBar.setValue(0)
        self.worker = None

    # -----------------------------  Slots  -----------------------------------
    def browse_images(self):
        directory = QFileDialog.getExistingDirectory(
            self, "Select Image Folder"
        )
        if directory:
            self.root_path.setText(directory)

    def browse_output(self):
        directory = QFileDialog.getExistingDirectory(
            self, "Selecciona carpeta de salida"
        )
        if directory:
            self.root_path_2.setText(directory)

    def start_processing(self):
        image_dir = self.root_path.text().strip()
        output_base = self.root_path_2.text().strip()

        if not os.path.isdir(image_dir):
            msg = QMessageBox(self)
            msg.setWindowTitle("Invalid Folder")
            msg.setText("Please select an existing image folder.")
            msg.setStyleSheet("color:black; background:white")
            msg.setStandardButtons(QMessageBox.Ok)

            button_ok = msg.button(QMessageBox.Ok)
            button_ok.setStyleSheet("background-color:silver")

            custom_icon = QPixmap(WARNING_ICON)
            msg.setIconPixmap(custom_icon)
            msg.exec_()
            return


        self.output_dir = os.path.join(output_base, "Results")
        os.makedirs(self.output_dir, exist_ok=True)
        self.progressBar.setValue(0)
        self.pushButton_2.setEnabled(False)

        self.worker = Worker(
            image_dir=image_dir,
            output_dir=self.output_dir,
            show_images=self.checkBox.isChecked()
        )
        self.worker.progress.connect(self.progressBar.setValue)
        self.worker.message.connect(self.statusbar.showMessage)
        self.worker.finished.connect(self.process_finished)
        self.worker.start()

    def process_finished(self):
        self.pushButton_2.setEnabled(True)

        msg = QMessageBox(self)
        msg.setWindowTitle("Done")
        msg.setText("Results have been generated in " + str(self.output_dir))
        msg.setStyleSheet("color:black; background:white")
        msg.setStandardButtons(QMessageBox.Ok)
        button_ok = msg.button(QMessageBox.Ok)
        button_ok.setStyleSheet("background-color:silver")

        # Cambiar el icono por uno propio (ejemplo: un check verde en png con fondo transparente)
        custom_icon = QPixmap(ICON_FILE)
        msg.setIconPixmap(custom_icon)

        msg.exec_()

    # Cancela el hilo si cierras la ventana ----------------------------------
    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.worker.abort()
            self.worker.wait()
        super().closeEvent(event)


# =================================  main  ====================================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.resize(950, 673)          # ajusta si lo deseas
    win.show()
    sys.exit(app.exec_())
