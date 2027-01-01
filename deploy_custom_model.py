import os
import yaml

# Import Axelera SDK modules
try:
    import axelera.app
    from axelera.voyager import create_inference_stream
    from axelera.compiler import Compiler
except ImportError:
    print("Warning: Axelera SDK (axelera.app, voyager, etc.) is not installed. Running in simulation mode.")
    create_inference_stream = None
    Compiler = None


def compile_and_quantize(yaml_path):
    """
    Reads the configuration from the YAML file, calibrates the model to INT8 format,
    and compiles it to run on the Metis card (AIPU) hardware.
    """
    print(
        f"Loading [{yaml_path}]. Starting calibration and compilation process...")

    if Compiler:
        # Initialize the Compiler and pass the YAML configuration
        compiler = Compiler(config=yaml_path)

        # Compile command:
        # target="metis": Optimize for the Axelera Metis card
        # precision="int8": Convert floating-point (FP32) weights to integer (INT8) weights (Quantization).
        # Under the hood, it uses images from 'calibration_dataset_path' in the YAML to measure data distribution.
        compiled_model_path = compiler.compile(
            target="metis", precision="int8")

        print(
            f"Model successfully compiled for the Metis card! Output: {compiled_model_path}")
        return compiled_model_path
    else:
        # Return a dummy output if the SDK is not installed on the system
        print("-> (Simulation) Model calibrated and compiled as INT8.")
        return "custom_model_compiled.blob"


def run_inference(model_config_path, video_source):
    """
    Loads the compiled model onto the Metis card using create_inference_stream,
    and runs frame-by-frame inference over the given video source.
    """
    print(f"\nStarting inference process on source '{video_source}'...")

    if create_inference_stream:
        # Start a stream by passing our network configuration or compiled model path to the SDK.
        stream = create_inference_stream(
            network=model_config_path, sources=[video_source])
        print("Stream started. Processing frames... Press (Ctrl+C) to exit\n")

        try:
            # Process each frame received from the stream in a loop
            for frame_idx, frame_result in enumerate(stream):
                detections = getattr(frame_result, 'detections', [])

                print(
                    f"Frame #{frame_idx:04d} | Detected Objects: {len(detections)}")

                # Iterate over each detection to retrieve results
                for det in detections:
                    label = getattr(det, 'label_name', 'Unknown')
                    score = getattr(det, 'confidence_score', 0.0)
                    bbox = getattr(det, 'bbox', [0, 0, 0, 0])

                    print(
                        f"  -> Detection: {label} (Score: {score:.2f}) | Box: {bbox}")

                # Exit after frame 50 as an example
                if frame_idx >= 50:
                    print("Reached the target number of frames for testing. Stopping.")
                    break

        except KeyboardInterrupt:
            print("\nStopped by user.")
        finally:
            # Safely release resources on the card when finished
            if hasattr(stream, 'stop'):
                stream.stop()
                print("Stream closed safely.")
    else:
        print("-> (Simulation) Inference loop ran and completed.")


if __name__ == "__main__":
    CONFIG_FILE = "custom_model.yaml"
    VIDEO_FILE = "video.mp4"  # Video source to connect for testing

    # STEP 1: Compile the model and calibrate it to INT8 format
    compiled_model = compile_and_quantize(CONFIG_FILE)

    # STEP 2: Run video processing (Inference) using the compiled model
    # We can pass either the YAML file directly or the compiled_model output to the SDK function.
    run_inference(CONFIG_FILE, VIDEO_FILE)
