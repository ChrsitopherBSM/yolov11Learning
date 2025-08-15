from ultralytics import YOLO
import torch

def main():
    # Carga el modelo entrenado
    model = YOLO("runs/detect/train78/weights/best.pt")

    # Verifica si usar GPU o CPU
    device = "cpu"
    print(f"Usando dispositivo: {device}")

    # --- 1. Probar con una imagen ---
    # model.predict(
    #     source="image.png",  # Ruta a tu imagen
    #     device=device,
    #     save=True,            # Guarda la imagen con resultados
    #     imgsz=640,
    #     conf=0.25              # Umbral de confianza
    # )

    # --- 2. Probar con un video ---
    # model.predict(
    #     source="video.mp4",
    #     device=device,
    #     save=True
    # )

    #--- 3. Probar con la cámara ---
    model.predict(
        source=0,  # Cámara web
        device=device,
        show=True
    )

if __name__ == "__main__":
    main()
