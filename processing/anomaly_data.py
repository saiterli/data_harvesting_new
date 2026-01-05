import os
import json
import cv2
from datetime import datetime

# def analyze_detections(results, model, config):
#     low_conf = 0
#     high_conf = 0
#     detected_objects = []

#     for r in results:
#         for box in r.boxes:
#             x1, y1, x2, y2 = box.xyxy[0].int().tolist()
#             conf = float(box.conf[0])
#             cls_id = int(box.cls[0])
#             cls_name = model.names[cls_id]

#             if cls_name not in config.VALID_CLASSES:
#                 continue

#             if conf < config.CONF_SPLIT:
#                 low_conf += 1
#             else:
#                 high_conf += 1

#             detected_objects.append({
#                 "class_name": cls_name,
#                 "confidence": round(conf, 3),
#                 "bbox": [x1, y1, x2, y2]
#             })

#     return low_conf, high_conf, detected_objects

def analyze_detections(results, model, config):
    low_conf = 0
    high_conf = 0
    detected_objects = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]

            if cls_name not in config.VALID_CLASSES:
                continue

            if conf < config.CONF_SPLIT:
                low_conf += 1
            else:
                high_conf += 1

            # MODIFIED SECTION: Changed list to dictionary
            detected_objects.append({
                "class_name": cls_name,
                "confidence": round(conf, 3),
                "bbox": {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                }
            })

    return low_conf, high_conf, detected_objects



def save_anomaly(frame, detected_objects, upload_dir):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    img_path = os.path.join(upload_dir, f"frame_{timestamp}.jpg")
    json_path = os.path.join(upload_dir, f"log_{timestamp}.json")

    cv2.imwrite(img_path, frame)

    with open(json_path, "w") as f:
        json.dump(detected_objects, f, indent=4)

    return timestamp

