Cashlifting Detection System
📌 Overview
The Cashlifting Detection System is an AI-powered CCTV surveillance tool designed to detect suspicious cash-handling behaviors (e.g., “cashlifting”) at retail counters in real time.
It uses YOLOv8 object detection combined with a rule-based alert engine to identify violations, log events, and generate visually annotated video evidence.

🚀 Features
Real-time CCTV / recorded video analysis

YOLOv8-based detection for:

typing

normal

cash

cashlifting 🔍 (primary suspicious activity)

Rule Engine for suspicious event triggers

Visual alert overlays + bounding boxes in output videos

Event logging and optional event-clip extraction

Robust to lighting, resolution, camera angles, and noise

Can be extended for live push notifications (SMS/email/Telegram)
Project Setup Instructions
1. Clone the Repository
   git clone <your-repo-url>
   cd cashlifting-detection-project

2. Set up Python Environment
It is recommended to create a virtual environment to manage dependencies cleanly:
  python -m venv venv
Activate the virtual environment:

On Windows:.\venv\Scripts\activate
On macOS/Linux:source venv/bin/activate
3. Install Dependencies
pip install -r requirements.txt
This will install essential libraries including:

ultralytics for YOLOv8

opencv-python for video processing

torch and numpy among others
4. Prepare the Dataset
Ensure your dataset is organized as follows:
data/
  train/
    images/
    labels/
  valid/
    images/
    labels/
  test/
    images/
    labels/
  data.yaml
5. Place the Trained Model Weights
Put your trained YOLOv8 model weights file best.pt inside the models/ folder.

6. Running the System
To train the model (optional):
python scripts/train_model.py
OR using the YOLO CLI:


yolo detect train data=data/data.yaml model=yolov8n.pt epochs=50 imgsz=640
To validate the trained model:

yolo detect val data=data/data.yaml model=models/best.pt
To run the alert detection on a video file:

python scripts/complete_system.py --input_video path/to/your/video.mp4
To generate a recorded demo video with alert overlays:

python scripts/record_alert_demo.py
Make sure to specify your input video path inside the record_alert_demo.py script.

7. Output
The processed annotated video will be saved as output_alert_demo.mp4 in the current working directory.

Alerts and detections will be logged in the terminal/console.

You can review the video to see alert bounding boxes and messages.

Additional Notes
Use absolute file paths in data.yaml and in scripts to avoid path errors, especially on Windows.

Make sure your video paths avoid Python string escape errors by using raw strings (prefix r"..."), double backslashes (\\), or forward slashes (/).

For real-time CCTV stream support, modify the input video path to point to your RTSP stream URL.

See the /docs/ folder for detailed documentation and demo videos.






