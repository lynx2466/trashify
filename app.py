import cv2
import base64
import numpy as np
from flask import Flask, render_template
from flask_socketio import SocketIO
from ultralytics import YOLO
from collections import defaultdict
import time

last_detection_time = {}
COOLDOWN =4.0  # seconds

item_counts = defaultdict(int)

# Flask setup

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")


# YOLO model

model = YOLO("C:\\Users\\singh\\OneDrive\\Desktop\\trasify\\trashify\\yolov8n.pt")  # Replace with your custom model path


# Utility

def normalize(label):
    return label.strip().lower()

IGNORE_CLASSES = ["person", "human"]

BIN_MAPPING = {
    "bottle": "Plastic Waste (recyclable)",
    "bottle cap": "Plastic Waste",
    "plastic bag - wrapper": "Plastic Waste",
    "plastic container": "Plastic Waste",
    "other plastic": "Plastic Waste",
    "straw": "Plastic Waste",
    "styrofoam piece": "Plastic Waste",
    "pop tab": "Plastic Waste",
    "lid": "Plastic Waste",
    "book":"Paper waste (recyclable)",
    "paper": "Paper Waste",
    "carton": "Paper Waste",
    "cup": "Paper Waste",

    "can": "Metal Waste",
    "aluminium foil": "Metal Waste",

    "broken glass": "Hazardous Waste",
    "cigarette": "Hazardous Waste",

    "other litter": "Other Waste",
    "unlabeled litter": "Other Waste"
}


# Webcam

cap = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = cap.read()
        if not success:
            break
        #yolo detection
        frame = cv2.resize(frame, (640, 480))
        results = model(frame, conf=0.4, verbose=False)

        detected_label = "None"
        detected_bin = "None"
        best_conf = 0

        for r in results:
            if r.boxes:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    raw_label = model.names[cls_id]

                
                now = time.time()
                # Cooldown check
                is_cooldown = (
                    raw_label in last_detection_time and now - last_detection_time[raw_label] < COOLDOWN
                )
                last_detection_time[raw_label] = now  # update last detected time
                if raw_label not in BIN_MAPPING:
                    continue
                #update UI
               
                detected_bin = BIN_MAPPING.get(raw_label, "Other Waste")
                detected_label = raw_label
                
                # ✅ Count update
                if is_cooldown:
                    pass
                else:
                    item_counts[raw_label] = item_counts.get(raw_label, 0) + 1

                # Draw bounding box, etc. (as usual)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, raw_label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        clean_counts = {}
        for k, v in item_counts.items():
            if k in BIN_MAPPING:
                clean_counts[k] = v
        # Encode frame
        _, buffer = cv2.imencode('.jpg', frame)
        frame_base64 = base64.b64encode(buffer).decode('utf-8')
        
        socketio.emit('video_frame', {
            'image': frame_base64,
            'label': detected_label,
            'bin': detected_bin,
            'counts':dict(item_counts)
        })

        socketio.sleep(0.03)  # ~30 FPS


# Routes

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/products')
def products():
    return render_template('products.html')

@app.route('/news')
def news():
    return render_template('news.html')

@app.route('/index')
def index():
    return render_template('index.html')




# Socket Events

@socketio.on('connect')
def start_stream():
    socketio.start_background_task(generate_frames)


# Run app

if __name__ == '__main__':
    socketio.run(app, host='0.0.0.0', port="8000")
