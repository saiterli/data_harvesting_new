def run_inference(model, frame, config):
    return model.predict(
        source=frame,
        imgsz=config.INFERENCE_SIZE,
        conf=config.CONF_THRESHOLD,
        device=config.DEVICE,
        verbose=False
    )
