import cv2
from ultralytics import YOLO
import cvzone
import time
import winsound
from twilio.rest import Client
import smtplib
from email.message import EmailMessage
from dotenv import load_dotenv
import os

# ---------------- LOAD ENV ---------------- #

load_dotenv()

account_sid = os.getenv("TWILIO_ACCOUNT_SID")
auth_token = os.getenv("TWILIO_AUTH_TOKEN")

client = Client(account_sid, auth_token)

# ---------------- REPORT VARIABLES ---------------- #

start_time = time.time()

total_people = set()
total_falls = 0
total_emergencies = 0

# ---------------- SMS ALERT ---------------- #

def send_sms():
    client.messages.create(
        body="Emergency Alert: A person has fallen and may need medical assistance.",
        from_=os.getenv("TWILIO_PHONE"),
        to=os.getenv("MY_PHONE")
    )

# ---------------- EMAIL ALERT ---------------- #

def send_email(frame):

    try:
        cv2.imwrite("fall_alert.jpg", frame)

        email = EmailMessage()
        email['Subject'] = "Medical Emergency Alert"
        email['From'] = os.getenv("EMAIL_SENDER")
        email['To'] = os.getenv("EMAIL_RECEIVER")

        email.set_content("A fall has been detected.")

        with open("fall_alert.jpg","rb") as f:
            email.add_attachment(
                f.read(),
                maintype="image",
                subtype="jpeg",
                filename="fall_alert.jpg"
            )

        with smtplib.SMTP_SSL("smtp.gmail.com",465) as smtp:
            smtp.login(os.getenv("EMAIL_SENDER"), os.getenv("EMAIL_PASSWORD"))
            smtp.send_message(email)

        print("✅ Email alert sent")

    except Exception as e:
        print("❌ Email failed:", e)

# ---------------- LOAD MODEL ---------------- #

model = YOLO("yolov8n-pose.pt")

cap = cv2.VideoCapture("fallss.mp4")

person_states = {}
last_box = None

# Skeleton connections
skeleton = [
    (5,7),(7,9),
    (6,8),(8,10),
    (5,6),
    (5,11),(6,12),
    (11,12),
    (11,13),(13,15),
    (12,14),(14,16)
]

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame,(960,720))

    results = model.track(frame, persist=True, conf=0.4)

    detected = False

    if results[0].boxes.id is not None:

        ids = results[0].boxes.id.cpu().numpy().astype(int)
        boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
        keypoints_list = results[0].keypoints.xy.cpu().numpy()

        for track_id, box, keypoints in zip(ids, boxes, keypoints_list):

            detected = True
            total_people.add(track_id)

            x1,y1,x2,y2 = box
            last_box = box

            h = y2-y1
            w = x2-x1
            ratio = h/w

            center_y = (y1+y2)//2

            if track_id not in person_states:

                person_states[track_id] = {
                    "prev_y": center_y,
                    "fall_time": None,
                    "emergency": False,
                    "fall_frames": 0
                }

            person = person_states[track_id]

            drop = center_y - person["prev_y"]
            person["prev_y"] = center_y

            # ---------------- DRAW SKELETON ---------------- #

            for kp in keypoints:
                x, y = int(kp[0]), int(kp[1])
                cv2.circle(frame,(x,y),6,(0,200,255),-1)

            for sk in skeleton:

                p1 = keypoints[sk[0]]
                p2 = keypoints[sk[1]]

                x1_l,y1_l = int(p1[0]), int(p1[1])
                x2_l,y2_l = int(p2[0]), int(p2[1])

                cv2.line(frame,(x1_l,y1_l),(x2_l,y2_l),(0,255,0),3)

            # ---------------- FALL DETECTION ---------------- #

            shoulder_y = keypoints[5][1]
            hip_y = keypoints[11][1]

            body_angle = abs(shoulder_y - hip_y)

            if ratio < 0.9 or drop > 20 or body_angle < 30:
                person["fall_frames"] += 1
            else:
                person["fall_frames"] = 0

            fall_detected = person["fall_frames"] > 8

            # ---------------- NORMAL PERSON ---------------- #

            if not fall_detected:

                person["fall_time"] = None
                person["emergency"] = False

                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
                cvzone.putTextRect(frame,"PERSON",(x1,y1),1,1)

            # ---------------- FALL DETECTED ---------------- #

            else:

                if person["fall_time"] is None:

                    person["fall_time"] = time.time()
                    total_falls += 1

                    print("⚠ FALL DETECTED")

                elapsed = time.time() - person["fall_time"]

                if elapsed < 3:

                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,165,255),3)

                    cv2.rectangle(frame,(0,0),(960,120),(0,165,255),-1)

                    cv2.putText(frame,
                                "⚠ FALL DETECTED",
                                (320,70),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1.5,
                                (0,0,0),
                                4)

                    print("Monitoring fallen person")

                else:

                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),3)

                    cv2.rectangle(frame,(0,0),(960,140),(0,0,255),-1)

                    cv2.putText(frame,
                                "🚨 MEDICAL EMERGENCY",
                                (220,60),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1.6,
                                (255,255,255),
                                4)

                    cv2.putText(frame,
                                "PERSON DOWN FOR 10+ SECONDS",
                                (180,110),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1,
                                (255,255,255),
                                3)

                    if not person["emergency"]:

                        total_emergencies += 1

                        print("🚨 EMERGENCY TRIGGERED")

                        for i in range(3):
                            winsound.Beep(2000,500)

                        send_sms()
                        send_email(frame)

                        person["emergency"] = True

    cv2.imshow("AI Fall Detection System",frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

# ---------------- FINAL REPORT ---------------- #

end_time = time.time()
runtime = round(end_time - start_time,2)

print("\n========== FALL DETECTION REPORT ==========")
print("Total persons detected:", len(total_people))
print("Total falls detected:", total_falls)
print("Total medical emergencies:", total_emergencies)
print("Program runtime:", runtime, "seconds")
print("===========================================")