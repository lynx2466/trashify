import cv2
import base64
import numpy as np
from flask import Flask, render_template
from flask_socketio import SocketIO
from ultralytics import YOLO


# Flask setup

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")


# YOLO model

model = YOLO("C:\\Users\\hp\\OneDrive\\Desktop\\uno_tarshify\\text\\yolov8n.pt")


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

        frame = cv2.resize(frame, (640, 480))
        results = model(frame, conf=0.4, verbose=False)

        detected_label = "None"
        detected_bin = "None"
        best_conf = 0

        for r in results:
            if r.boxes:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    raw_label = model.names[cls_id]
                    label = normalize(raw_label)

                    if label in IGNORE_CLASSES:
                        continue

                    if conf > best_conf:
                        best_conf = conf
                        detected_label = raw_label
                        detected_bin = BIN_MAPPING.get(label, "Other Waste")

                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                        cv2.putText(frame, raw_label, (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        # Encode frame
        _, buffer = cv2.imencode('.jpg', frame)
        frame_base64 = base64.b64encode(buffer).decode('utf-8')

        socketio.emit('video_frame', {
            'image': frame_base64,
            'label': detected_label,
            'bin': detected_bin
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
