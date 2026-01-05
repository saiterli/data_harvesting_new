import cv2

def draw_detections(frame, results, model, config):
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            conf = float(box.conf[0])
            cls_name = model.names[int(box.cls[0])]

            if cls_name not in config.VALID_CLASSES:
                continue

            color = (0, 255, 0) if conf >= config.CONF_SPLIT else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"{cls_name} {conf:.2f}",
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    return frame


def draw_fps(frame, fps):
    cv2.putText(
        frame, f"FPS: {fps:.2f}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )