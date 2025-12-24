from ultralytics import YOLO
#import torch
#print(torch.cuda.is_available())  # Should return True   

# Load a COCO-pretrained YOLOv8n model
model = YOLO("yolov8n.pt")

# Display model information (optional)
model.info()

# Train the model on the COCO8 example dataset for 100 epochs
results = model.train(data="D:\\taco\\archive\data.yaml", epochs=1, imgsz=640) #device ="cuda" )

# Run inference with the YOLOv8n model on the 'bus.jpg' image
results = model("D:\\taco\\archive\\test\\images\\000004_jpg.rf.9da65fb141388e0b5f851e4847eb594a.jpg")
