from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import cv2

# Test if everything is installed correctly
def test_deepsort_installation():
    print("Testing DeepSORT installation...")
    
    # Test YOLO model loading
    try:
        model = YOLO('runs/detect/cashlifting_model/weights/best.pt')
        print("✅ YOLOv8 model loaded successfully")
        print(f"   Model classes: {model.names}")
    except Exception as e:
        print(f"❌ YOLOv8 error: {e}")
        return
    
    # Test DeepSORT tracker initialization
    try:
        tracker = DeepSort(max_age=50)
        print("✅ DeepSORT tracker initialized successfully")
    except Exception as e:
        print(f"❌ DeepSORT error: {e}")
        return
    
    print("🎉 Everything is ready for cashlifting detection with tracking!")
    print("Next step: Process a video file")

if __name__ == "__main__":
    test_deepsort_installation()
