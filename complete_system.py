import os
import sys
import time
from datetime import datetime
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import cv2
from mobile_alert_system import handle_cashlifting_alert


class CompleteCashliftingSystem:
    def __init__(self):
        """Complete All-in-One Cashlifting Detection System"""
        print("🛡️  COMPLETE CASHLIFTING DETECTION SYSTEM")
        print("=" * 50)
        try:
            # Load your trained model
            self.model = YOLO('runs/detect/cashlifting_model/weights/best.pt')
            print("✅ YOLOv8 model loaded successfully")
            print(f"📊 Classes: {list(self.model.names.values())}")
            # Initialize tracker
            self.tracker = DeepSort(max_age=50, n_init=3)
            print("✅ DeepSORT tracker initialized")
            self.system_ready = True
        except Exception as e:
            print(f"❌ System initialization error: {e}")
            self.system_ready = False

    def test_on_images(self):
        """Test your model on test images"""
        if not self.system_ready:
            print("❌ System not ready")
            return
        print("\n🧪 TESTING MODEL ON IMAGES")
        print("=" * 30)
        test_path = "test/images"
        if not os.path.exists(test_path):
            print(f"❌ Test images folder not found: {test_path}")
            return
        image_files = [f for f in os.listdir(test_path) if f.lower().endswith(('.jpg','.jpeg','.png'))]
        if not image_files:
            print("❌ No image files found")
            return
        print(f"📁 Found {len(image_files)} test images")
        total_detections = 0
        cashlifting_detections = 0
        for i, img_file in enumerate(image_files[:5]):
            img_path = os.path.join(test_path, img_file)
            print(f"\n🖼️  Testing image {i+1}: {img_file}")
            results = self.model.predict(img_path, conf=0.3, save=True, name=f'complete_test_{i+1}')
            image_detections = 0
            for result in results:
                if result.boxes is not None:
                    image_detections = len(result.boxes)
                    total_detections += image_detections
                    for box in result.boxes:
                        conf = float(box.conf[0])
                        cls_id = int(box.cls[0])
                        class_name = self.model.names[cls_id]
                        if class_name == 'cashlifting':
                            cashlifting_detections += 1
                            print(f"   🚨 ALERT: {class_name} detected! Confidence: {conf:.2f}")
                        else:
                            print(f"   ✅ Normal: {class_name} detected, Confidence: {conf:.2f}")
            if image_detections == 0:
                print("   ℹ️  No detections found")
        print(f"\n📊 RESULTS SUMMARY:")
        print(f"   Total detections: {total_detections}")
        print(f"   Cashlifting alerts: {cashlifting_detections}")
        print(f"   Alert rate: {(cashlifting_detections/max(total_detections,1)*100):.1f}%")
        print("📂 Annotated images saved in runs/detect/complete_test_*/")

    def process_video_file(self):
        """Process a video file for cashlifting detection"""
        if not self.system_ready:
            print("❌ System not ready")
            return
        print("\n🎥 VIDEO FILE PROCESSING")
        print("=" * 25)
        video_path = input("📁 Enter video file path: ").strip()
        if not os.path.exists(video_path):
            print(f"❌ Video file not found: {video_path}")
            return
        print(f"🎬 Processing: {video_path}")
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        frame_count = 0
        cashlifting_count = 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame_count += 1
            results = self.model(frame, conf=0.3, verbose=False)
            for result in results:
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)
                    for box, conf, cls_id in zip(boxes, confidences, class_ids):
                        class_name = self.model.names[cls_id]
                        if class_name == 'cashlifting':
                            cashlifting_count += 1
                            handle_cashlifting_alert(
                                video_source=video_path,
                                alert_frame=frame_count,
                                alert_data={
                                    'location': 'Store Camera 1',
                                    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                                    'camera_id': 'cam1',
                                    'confidence': float(conf),
                                    'count': cashlifting_count,
                                    'alert_id': f"ALERT_{int(time.time()*1000)}"
                                }
                            )
            # Optional: show progress
            if frame_count % int(fps*5) == 0:
                print(f"Processed {frame_count} frames, Cashlifting count: {cashlifting_count}")
        cap.release()
        print("✅ Video processing complete!")
        print("📂 Results saved in: runs/detect/video_analysis/")

    def live_webcam_demo(self):
        """Live webcam demonstration"""
        if not self.system_ready:
            print("❌ System not ready")
            return
        print("\n📹 LIVE WEBCAM DEMO")
        print("=" * 20)
        print("🔴 Starting live detection... Press 'q' to quit")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Cannot access webcam")
            return
        frame_count = 0
        cashlifting_count = 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame_count += 1
            if frame_count % 5 == 0:
                results = self.model(frame, conf=0.3, verbose=False)
                for result in results:
                    if result.boxes is not None:
                        boxes = result.boxes.xyxy.cpu().numpy()
                        confidences = result.boxes.conf.cpu().numpy()
                        class_ids = result.boxes.cls.cpu().numpy().astype(int)
                        for box, conf, cls_id in zip(boxes, confidences, class_ids):
                            x1,y1,x2,y2 = map(int, box)
                            class_name = self.model.names[cls_id]
                            if class_name == 'cashlifting':
                                color=(0,0,255); label=f"⚠️ CASHLIFTING: {conf:.2f}"
                                cashlifting_count += 1
                                handle_cashlifting_alert(
                                    video_source=0,
                                    alert_frame=frame_count,
                                    alert_data={
                                        'location':'Store Camera 1',
                                        'timestamp':datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                                        'camera_id':'cam1',
                                        'confidence':float(conf),
                                        'count':cashlifting_count,
                                        'alert_id':f"ALERT_{int(time.time()*1000)}"
                                    }
                                )
                            elif class_name=='cash':
                                color=(0,255,255); label=f"💰 CASH: {conf:.2f}"
                            elif class_name=='typing':
                                color=(0,255,0); label=f"✅ TYPING: {conf:.2f}"
                            else:
                                color=(255,0,0); label=f"👁️ NORMAL: {conf:.2f}"
                            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                            cv2.putText(frame,label,(x1,y1-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2)
            cv2.putText(frame,f"Frame: {frame_count} | Alerts: {cashlifting_count}",(10,30),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
            cv2.imshow('Cashlifting Detection - Live Demo',frame)
            if cv2.waitKey(1)&0xFF==ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()
        print(f"✅ Demo completed! Total alerts triggered: {cashlifting_count}")

    def system_status(self):
        """Display system status"""
        print("\n📊 SYSTEM STATUS")
        print("=" * 16)
        print(f"🛡️  System: {'✅ Ready' if self.system_ready else '❌ Error'}")
        print(f"🧠 Model: {'✅ Loaded' if hasattr(self,'model') else '❌ Not loaded'}")
        print(f"👁️  Tracker: {'✅ Ready' if hasattr(self,'tracker') else '❌ Not ready'}")
        if hasattr(self,'model'):
            print(f"📊 Classes: {list(self.model.names.values())}")
        print(f"⏰ Status check: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

def main():
    system = CompleteCashliftingSystem()
    while True:
        print("\n🛡️  CASHLIFTING DETECTION SYSTEM - MAIN MENU")
        print("=" * 50)
        print("1. 🧪 Test Model on Images")
        print("2. 🎥 Process Video File")
        print("3. 📹 Live Webcam Demo")
        print("4. 📊 System Status")
        print("5. ❌ Exit")
        choice = input("\nSelect option (1-5): ").strip()
        try:
            if choice=='1': system.test_on_images()
            elif choice=='2': system.process_video_file()
            elif choice=='3': system.live_webcam_demo()
            elif choice=='4': system.system_status()
            elif choice=='5': print("\n👋 Thank you!") ; break
            else: print("❌ Invalid choice. Please select 1-5.")
        except KeyboardInterrupt:
            print("\n⏹️  Operation cancelled")
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__=="__main__":
    main()
