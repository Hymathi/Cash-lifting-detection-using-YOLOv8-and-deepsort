import os
import cv2
import time
from datetime import datetime
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders

def handle_cashlifting_alert(video_source, alert_frame, alert_data):
    """
    Extract a 10-second clip around the alert_frame and send it via SMS/email.
    """
    # 1. Extract 10-second clip
    os.makedirs('alert_clips', exist_ok=True)
    cap = cv2.VideoCapture(video_source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    start_frame = max(0, alert_frame - int(5 * fps))
    end_frame   = alert_frame + int(5 * fps)
    clip_filename = f"alert_clips/{alert_data['alert_id']}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(clip_filename, fourcc, fps, (width, height))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_num = start_frame
    while frame_num <= end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        # Overlay alert text
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        cv2.putText(frame, f"ALERT {alert_data['alert_id']} {timestamp}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        out.write(frame)
        frame_num += 1
    cap.release()
    out.release()

    # 2. Build SMS message
    sms_message = (
        f"🚨 CASHLIFTING ALERT!\n"
        f"Location: {alert_data['location']}\n"
        f"Time:     {alert_data['timestamp']}\n"
        f"Confidence: {alert_data['confidence']:.2f}\n"
        f"Incidents: {alert_data['count']}\n"
        f"Video clip: attached"
    )

    # 3. Send email with video attachment
    smtp_server = "smtp.gmail.com"
    smtp_port   = 587
    sender      = "your_email@gmail.com"
    password    = "your_app_password"
    recipient   = "manager@company.com"

    msg = MIMEMultipart()
    msg["From"]    = sender
    msg["To"]      = recipient
    msg["Subject"] = f"🚨 Cashlifting Alert - {alert_data['alert_id']}"

    # Attach SMS text as email body
    msg.attach(MIMEText(sms_message, "plain"))

    # Attach the 10s video clip
    with open(clip_filename, "rb") as f:
        part = MIMEBase("application", "octet-stream")
        part.set_payload(f.read())
    encoders.encode_base64(part)
    part.add_header("Content-Disposition",
                    f'attachment; filename="{os.path.basename(clip_filename)}"')
    msg.attach(part)

    # Send it
    server = smtplib.SMTP(smtp_server, smtp_port)
    server.starttls()
    server.login(sender, password)
    server.send_message(msg)
    server.quit()

    print(f"📧 Alert email with clip sent: {clip_filename}")
    return True
