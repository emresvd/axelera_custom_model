# Axelera Voyager SDK - Custom Weights Guide

This project is designed to run your own custom-trained object detection model (e.g., YOLOv8, RT-DETR, etc. trained on a custom dataset) on the Axelera Metis card.

## Logic Behind the Steps and Concepts

### 1. What Does the YAML Configuration Do? (`custom_model.yaml`)
The Axelera Voyager SDK uses **Model Zoo standards** to manage the hardware compiler, preprocessing, and inference stages.
The YAML file instructs the system as follows:
- *My model is located here (`weight_path`).*
- *Resize the image to these dimensions (resize/letterbox) before feeding it to the model (`preprocessing`).*
- *Convert the raw numeric matrices output by the model into bounding boxes (`bbox`) and scores (`postprocessing`: NMS, Decode).*
- *Use these images as a reference when compressing the model for the card (`calibration_dataset`).*

### 2. What Are INT8 Format and Calibration? Why Are They Needed?
Models are typically trained in **FP32 (32-bit Floating Point)** precision (which captures high detail but requires heavy computation).
To achieve massive performance, AI accelerators like Axelera Metis run models in **INT8 (8-bit Integer)** format. This process is called **Quantization**.

**What Does the Calibration Dataset Do?**
When compressing from 32 bits to 8 bits, some information loss occurs (for example, rounding errors might cause a bus to be misclassified as a car). The Compiler feeds the sample test images provided under `calibration_dataset_path` through the model and analyzes the numerical range of the activations (e.g., between -1.5 and +4.2). This allows it to generate the most optimal INT8 weights during 8-bit slicing without losing critical data (preserving accuracy).

### 3. Deployment Process (`deploy_custom_model.py`)
The Python script combines these two steps:
1. **`Compiler()`:** Reads the YAML, loads the model and calibration images, and compiles an INT8 `.blob` or custom hardware file.
2. **`create_inference_stream()`:** Loads the compiled model into the card's memory (RAM) and streams pixels from a camera/video to the card to get frame-by-frame results.

## Running
```bash
docker compose up --build
```
