from ultralytics import YOLO


def main():
    model = YOLO("yolo11s.pt")
    results = model.train(
        data="data.yaml",
        epochs=200,
        imgsz=640,
        batch=8,
        patience = 50,
        lr0=0.01,
        lrf=0.1,
        weight_decay=0.0005,
        optimizer="AdamW",
        seed=42,
        overlap_mask=True,
        plots=True,
        save=True,
        save_period=10,
        val=True,
    )


if __name__ == "__main__":
    main()
