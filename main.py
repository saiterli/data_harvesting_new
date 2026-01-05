import cv2
import config

from core.model_loader import load_model
from core.video_reader import open_video
from core.detector import run_inference
from core.bounding_box import draw_detections , draw_fps
from processing.anomaly_data import analyze_detections , save_anomaly
from utils.helpers import calculate_fps

def main():
    print(f"Using device: {config.DEVICE}")

    model = load_model(config.MODEL_PATH, config.DEVICE)
    cap, width, height, fps_in = open_video(config.VIDEO_PATH)

    prev_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        source = frame

        results = run_inference(model, frame, config)

        ## Debug_Code_Start

        # buckets = {">=0.9": 0,">=0.8": 0,">=0.7": 0,">=0.6": 0,">=0.5": 0,">=0.4": 0,">=0.3": 0,"<0.3": 0}
        # total_objects = 0
        # for r in results:
        #     if r.boxes is None:
        #         continue
        #     for box in r.boxes:
        #         conf = float(box.conf[0])
        #         total_objects += 1

        #         if conf >= 0.9:
        #             buckets[">=0.9"] += 1
        #         elif conf >= 0.8:
        #             buckets[">=0.8"] += 1
        #         elif conf >= 0.7:
        #             buckets[">=0.7"] += 1
        #         elif conf >= 0.6:
        #             buckets[">=0.6"] += 1
        #         elif conf >= 0.5:
        #             buckets[">=0.5"] += 1
        #         elif conf >= 0.4:
        #             buckets[">=0.4"] += 1
        #         elif conf >= 0.3:
        #             buckets[">=0.3"] += 1
        #         else:
        #             buckets["<0.3"] += 1
        # # Print per-frame statistics
        # print("📊 Frame Detection Stats")
        # print(f"Total objects detected: {total_objects}")
        # for k, v in buckets.items():
        #     print(f"{k}: {v}", end=" | ")
        # print("\n" + "-" * 60)

        ##Debug_Code_End

        low_conf, high_conf, detected_objects = analyze_detections(
            results, model, config
        )

        frame = draw_detections(frame, results, model, config)

        if config.SHOW_FPS:
            fps, prev_time = calculate_fps(prev_time)
            draw_fps(frame, fps)

        if low_conf >= config.SAVE_THRESHOLD:
            save_anomaly(source, detected_objects, config.UPLOAD_DIR)

        cv2.imshow("YOLOv8 - Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Processing completed.")


if __name__ == "__main__":
    main()
