from ultralytics import YOLO

def load_model(model_path, device):
    model = YOLO(model_path)
    model.to(device)
    model.fuse()
    return model
