import torch
import os

# ===========================
# Paths
# ===========================
MODEL_PATH = "yolov8n.pt"
# VIDEO_PATH = "/home/orin13/Desktop/Data_Harvesting/camera_4_LHD.mov"
VIDEO_PATH = "/home/orin13/Desktop/yolo_pipeline/videos/dash.mp4"
UPLOAD_DIR = "upload"

# ===========================
# Detection Config
# ===========================
CONF_THRESHOLD = 0.3
CONF_SPLIT = 0.5
SAVE_THRESHOLD = 5
INFERENCE_SIZE = 640

# ===========================
# Display Config
# ===========================
SHOW_FPS = True
# DISPLAY_SCALE = 0.4

# ===========================
# Classes of Interest
# ===========================
VALID_CLASSES = ['person', 'bicycle', 'car', 'bus', 'truck']

# ===========================
# Device
# ===========================
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ===========================
# Ensure directories
# ===========================
os.makedirs(UPLOAD_DIR, exist_ok=True)
