import cv2

def calculate_fps(prev_time):
    curr_time = cv2.getTickCount()
    fps = cv2.getTickFrequency() / (curr_time - prev_time) if prev_time else 0
    return fps, curr_time
