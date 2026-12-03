# PCB Defect Detection - Sample Images

## Overview
This folder contains annotated sample images from the Automated Quality Inspection System for PCB manufacturing.

## Dataset Information
- **Manufacturing Item**: Printed Circuit Boards (PCBs)
- **Defect Types**: 6 types
  - Missing_hole
  - Mouse_bite
  - Open_circuit
  - Short
  - Spur
  - Spurious_copper
- **Total Samples**: 15
- **Model**: YOLOv5 (trained on PCB defects dataset)

## Annotation Format
- **Red boxes**: Critical defects
- **Orange boxes**: Major defects
- **Yellow boxes**: Minor defects
- **Green dots**: Defect center coordinates (x, y)

## Files
- `defective_samples/`: Annotated images showing detected defects
- `annotations/`: JSON files with detailed detection information including:
  - Defect type classification
  - Confidence scores
  - Bounding box coordinates
  - Center coordinates (x, y) in pixels
  - Severity assessment

## Inspection Results
Total Inspected: 15
- Pass: 0
- Warning: 0
- Conditional: 0
- Reject: 15

## Usage
These samples demonstrate the automated inspection system's ability to:
1. Detect defect regions with bounding boxes
2. Classify defect types with confidence scores
3. Provide pixel-level center coordinates
4. Assess defect severity

Generated: 2026-01-10 21:09:51
