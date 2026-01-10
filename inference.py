#!/usr/bin/env python3
"""
PCB Defect Detection - Inference Script
Automated Quality Inspection System using YOLOv5
"""

import torch
import cv2
import json
import sys
import os

def inspect_pcb(image_path, model_path='models/pcb_defect_detector_yolov5.pt', conf=0.25):
    """Run defect inspection on single PCB image"""
    
    # Load model
    model = torch.hub.load('ultralytics/yolov5', 'custom', 
                          path=model_path, trust_repo=True)
    model.conf = conf
    
    # Run inference
    results = model(image_path)
    
    # Get detections
    detections = results.pandas().xyxy[0]
    
    # Process results
    defects = []
    for idx, row in detections.iterrows():
        defect = {
            "defect_id": idx + 1,
            "defect_type": str(row['name']),
            "confidence": float(row['confidence']),
            "bounding_box": {
                "x1": int(row['xmin']),
                "y1": int(row['ymin']),
                "x2": int(row['xmax']),
                "y2": int(row['ymax'])
            },
            "center_coordinates": {
                "x": int((row['xmin'] + row['xmax']) / 2),
                "y": int((row['ymin'] + row['ymax']) / 2)
            }
        }
        defects.append(defect)
    
    # Create report
    report = {
        "image_path": image_path,
        "total_defects": len(defects),
        "inspection_status": "REJECT" if len(defects) > 0 else "PASS",
        "defects": defects
    }
    
    return report

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inference.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not os.path.exists(image_path):
        print(f"Error: Image not found: {image_path}")
        sys.exit(1)
    
    print(f"Inspecting: {image_path}")
    results = inspect_pcb(image_path)
    
    print(f"\nInspection Results:")
    print(f"Status: {results['inspection_status']}")
    print(f"Defects detected: {results['total_defects']}")
    
    if results['total_defects'] > 0:
        print(f"\nDefect details:")
        for defect in results['defects']:
            print(f"  - {defect['defect_type']}: {defect['confidence']:.2%}")
            print(f"    Center: ({defect['center_coordinates']['x']}, {defect['center_coordinates']['y']})")
    
    # Save to JSON
    output_json = image_path.replace('.jpg', '_inspection.json').replace('.png', '_inspection.json')
    with open(output_json, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to: {output_json}")
