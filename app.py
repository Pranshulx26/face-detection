import gradio as gr
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global variables
facetracker = None
detection_count = 0
frame_count = 0


def load_model():
    """Load the face detection model with error handling"""
    global facetracker
    try:
        facetracker = tf.keras.models.load_model('facetracker.keras')
        logger.info("Model loaded successfully")
        return True, "Model loaded successfully"
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return False, f"Model loading failed: {str(e)}"


def draw_bounding_box(image, x1, y1, x2, y2, confidence):
    """Draw a clean bounding box with confidence score"""
    # Create a writable copy of the image
    image = image.copy()

    # Ensure coordinates are integers and within bounds
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(int, [max(0, x1), max(0, y1), min(w, x2), min(h, y2)])

    # Draw rectangle
    color = (0, 255, 0)  # Green
    thickness = 2
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

    # Add confidence label
    label = f"Face: {confidence:.1%}"
    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]

    # Label background
    cv2.rectangle(image, (x1, y1 - label_size[1] - 10),
                  (x1 + label_size[0], y1), color, -1)

    # Label text
    cv2.putText(image, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return image


def detect_face_in_frame(frame):
    """Process a single frame for face detection"""
    global detection_count, frame_count

    if facetracker is None:
        return add_error_message(frame, "Model not loaded")

    if frame is None:
        return np.zeros((480, 640, 3), dtype=np.uint8)

    # Create a writable copy of the frame
    frame = frame.copy()
    frame_count += 1

    try:
        # Preprocess frame
        h, w = frame.shape[:2]

        # Crop to center square for better detection
        size = min(h, w)
        start_x = (w - size) // 2
        start_y = (h - size) // 2
        cropped = frame[start_y:start_y + size, start_x:start_x + size]

        # Convert and resize
        rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
        resized = tf.image.resize(rgb, (120, 120))
        normalized = np.expand_dims(resized / 255.0, 0)

        # Predict
        predictions = facetracker.predict(normalized, verbose=0)
        confidence = float(predictions[0][0])
        coords = predictions[1][0]

        # Draw detection if confidence is high enough
        if confidence > 0.5:
            detection_count += 1

            # Scale coordinates back to cropped image
            x1, y1, x2, y2 = coords * size

            # Adjust for original frame
            x1 += start_x
            x2 += start_x
            y1 += start_y
            y2 += start_y

            frame = draw_bounding_box(frame, x1, y1, x2, y2, confidence)

        # Add stats overlay
        stats_text = f"Frames: {frame_count} | Detections: {detection_count}"
        cv2.putText(frame, stats_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    except Exception as e:
        logger.error(f"Detection error: {e}")
        frame = add_error_message(frame, f"Detection failed: {str(e)[:30]}")

    return frame


def add_error_message(frame, message):
    """Add error message overlay to frame"""
    if frame is None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
    else:
        # Create a writable copy of the frame
        frame = frame.copy()

    cv2.putText(frame, message, (10, frame.shape[0] // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    return frame


def process_uploaded_image(image):
    """Process uploaded image for face detection"""
    if image is None:
        return None, "No image provided"

    if facetracker is None:
        return add_error_message(image, "Model not loaded"), "Model not loaded"

    try:
        # Create a writable copy of the image
        image = image.copy()

        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            rgb = image

        # Resize for model
        h, w = rgb.shape[:2]
        resized = tf.image.resize(rgb, (120, 120))
        normalized = np.expand_dims(resized / 255.0, 0)

        # Predict
        predictions = facetracker.predict(normalized, verbose=0)
        confidence = float(predictions[0][0])
        coords = predictions[1][0]

        # Draw detection if confidence is high enough
        if confidence > 0.5:
            x1, y1, x2, y2 = coords * [w, h, w, h]
            image = draw_bounding_box(image, x1, y1, x2, y2, confidence)
            status = f"✅ Face detected with {confidence:.1%} confidence"
        else:
            status = f"❌ No face detected (confidence: {confidence:.1%})"

        return image, status

    except Exception as e:
        logger.error(f"Image processing error: {e}")
        return add_error_message(image, "Processing failed"), f"❌ Error: {str(e)}"


def reset_stats():
    """Reset detection statistics"""
    global detection_count, frame_count
    detection_count = 0
    frame_count = 0
    return "📊 Statistics reset successfully!"


def create_interface():
    """Create the Gradio interface"""

    # Load model
    model_loaded, model_status = load_model()

    with gr.Blocks(title="Face Detection System", theme=gr.themes.Soft()) as app:
        # Header
        gr.Markdown("""
        # 🎯 AI Face Detection System
        ### Real-time face detection powered by deep learning
        """)

        # Model status
        gr.Markdown(f"**Model Status:** {model_status}")

        with gr.Tabs():
            # Live Detection Tab
            with gr.TabItem("📹 Live Detection"):
                gr.Markdown("### Real-time face detection from your webcam")

                with gr.Row():
                    with gr.Column():
                        webcam = gr.Image(
                            sources=["webcam"],
                            streaming=True,
                            label="Webcam Feed"
                        )

                        with gr.Row():
                            reset_btn = gr.Button("🔄 Reset Stats", variant="secondary")

                    with gr.Column():
                        output_video = gr.Image(label="Detection Results")
                        status_display = gr.Textbox(
                            label="Status",
                            value="Ready for detection...",
                            interactive=False
                        )

                # Set up streaming
                webcam.stream(
                    fn=detect_face_in_frame,
                    inputs=webcam,
                    outputs=output_video,
                    stream_every=0.1
                )

                reset_btn.click(
                    fn=reset_stats,
                    outputs=status_display
                )

            # Image Upload Tab
            with gr.TabItem("🖼️ Image Upload"):
                gr.Markdown("### Upload an image for face detection")

                with gr.Row():
                    with gr.Column():
                        input_image = gr.Image(
                            sources=["upload"],
                            type="numpy",
                            label="Upload Image"
                        )
                        detect_btn = gr.Button("🔍 Detect Face", variant="primary")

                    with gr.Column():
                        output_image = gr.Image(label="Detection Results")
                        result_status = gr.Textbox(
                            label="Detection Status",
                            interactive=False
                        )

                detect_btn.click(
                    fn=process_uploaded_image,
                    inputs=input_image,
                    outputs=[output_image, result_status]
                )

        # Footer
        gr.Markdown("""
        ---
        **Instructions:**
        - **Live Detection:** Click webcam to start real-time detection
        - **Image Upload:** Upload any image file to detect faces
        - Detection threshold: 50% confidence
        """)

    return app


if __name__ == "__main__":
    print("🚀 Starting Face Detection System...")

    app = create_interface()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        debug=False
    )