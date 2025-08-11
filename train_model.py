from ultralytics import YOLO

# Load a model
model = YOLO('yolov8n.pt')  # load a pretrained model

# Train the model
results = model.train(
    data='data.yaml',          # path to dataset YAML
    epochs=100,                # number of training epochs
    imgsz=640,                 # training image size
    batch=16,                  # batch size
    name='cashlifting_model',  # name for the training run
    device='cpu',              # use 'cuda' if you have GPU
    verbose=True
)

print("Training completed successfully!")
print(f"Best model saved at: runs/detect/cashlifting_model/weights/best.pt")
