# from ultralytics import YOLO

# # Cargar un modelo YOLOv11 preentrenado
# model = YOLO("yolo11n.pt")

# # Entrenar con tu dataset
# model.train(
#     data="datasets/mi_dataset/data.yaml",
#     epochs=100,
#     imgsz=640,
#     batch=-1,  # ajuste automático
#     device=0   # GPU
# )


# | Modelo       | Tamaño / Ligerza                              | Parámetros aprox |
# | ------------ | --------------------------------------------- | ---------------- |
# | `yolo11n.pt` | Nano (ligero) → ideal para CPU y Raspberry Pi | 2.5M             |
# | `yolo11s.pt` | Small                                         | \~7M             |
# | `yolo11m.pt` | Medium                                        | \~20M            |
# | `yolo11l.pt` | Large                                         | \~50M            |


from ultralytics import YOLO
import torch

def main():
    # 🔹 Verificación de GPU
    if not torch.cuda.is_available():
        print("No se detecta GPU. Se entrenará en CPU.")
        device_to_use = "cpu"
    else:
        print(f" GPU detectada: {torch.cuda.get_device_name(0)}")
        device_to_use = 0  # GPU 0

    # 🔹 Carga del modelo
    model = YOLO("yolo11n.pt")

    # 🔹 Entrenamiento optimizado para RTX 4050
    model.train(
        data="datasets/mi_dataset/data.yaml",
        epochs=100,
        imgsz=640,
        device=device_to_use,
        batch=16,        # Cambia si falta memoria: 8 o 32 según VRAM
        workers=0,       # Importante para Windows
        cache=True,
        amp=True
    )

if __name__ == "__main__":
    main()