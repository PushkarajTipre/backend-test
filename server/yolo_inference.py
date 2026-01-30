#!/usr/bin/env python3
"""
YOLO inference script using ultralytics
Called from Node.js to process images with .pt model
"""
import sys
import json
import cv2
from pathlib import Path
from ultralytics import YOLO

def main():
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Usage: python yolo_inference.py <image_path> [model_path]"}))
        sys.exit(1)
    
    image_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else "aimodels/best_006.pt"
    
    if not Path(image_path).exists():
        print(json.dumps({"error": f"Image not found: {image_path}"}))
        sys.exit(1)
    
    if not Path(model_path).exists():
        print(json.dumps({"error": f"Model not found: {model_path}"}))
        sys.exit(1)
    
    try:
        # Load model
        model = YOLO(model_path, task='detect')
        
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            print(json.dumps({"error": f"Failed to read image: {image_path}"}))
            sys.exit(1)
        
        orig_h, orig_w = image.shape[:2]
        
        # Run inference (YOLO handles preprocessing internally)
        results = model.predict(
            image,
            conf=0.5,
            imgsz=640,
            verbose=False
        )
        
        # Process results
        detections = []
        total_count = 0
        
        if len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            total_count = len(boxes)
            
            for box in boxes:
                # Get coordinates (already in original image space)
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
                conf = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())
                class_name = results[0].names[cls]
                
                detections.append({
                    "class": class_name,
                    "confidence": round(conf, 3),
                    "bbox": [float(x1), float(y1), float(x2), float(y2)]
                })
        
        # Output JSON result
        result = {
            "success": True,
            "total_count": total_count,
            "detections": detections,
            "original_size": [orig_w, orig_h]
        }
        
        print(json.dumps(result))
        
    except Exception as e:
        print(json.dumps({"error": str(e)}))
        sys.exit(1)

if __name__ == "__main__":
    main()
