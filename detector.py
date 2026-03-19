# detector.py - Jetson optimized version
import cv2
import numpy as np
from ultralytics import YOLO
from sections import (load_sections, get_section_for_person,
                      calculate_workers_needed, get_cleaning_priority)
import os

class CrowdDetector:
    def __init__(self, model_path='best.pt'):
        print("Loading model on Jetson...")

        # Use TensorRT engine if available, else fall back to .pt
        engine_path = model_path.replace('.pt', '.engine')
        if os.path.exists(engine_path):
            print(f"✅ Using TensorRT engine: {engine_path}")
            self.model = YOLO(engine_path)
        else:
            print(f"⚠️ TensorRT not found, using: {model_path}")
            self.model = YOLO(model_path)

        self.sections = load_sections()
        print("✅ Model loaded!")

    def reload_sections(self):
        self.sections = load_sections()

    def detect_and_count(self, frame):
        frame = cv2.resize(frame, (1280, 720))

        results = self.model.predict(
            source=frame,
            classes=[0],
            conf=0.4,
            verbose=False,
            device=0   # Force GPU on Jetson
        )

        section_counts = {sid: 0 for sid in self.sections}
        total_people   = 0
        detections     = []

        for box in results[0].boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
            conf = float(box.conf[0])
            cx   = (x1 + x2) // 2
            cy   = (y1 + y2) // 2

            section_id = get_section_for_person(cx, cy, self.sections)
            if section_id:
                section_counts[section_id] += 1
            total_people += 1

            detections.append({
                'bbox':    (x1, y1, x2, y2),
                'conf':    conf,
                'section': section_id,
                'center':  (cx, cy)
            })

        annotated = self.draw_frame(frame.copy(), detections, section_counts)
        heatmap   = self.generate_heatmap(frame.copy(), detections)

        section_data = {}
        for sid, sec in self.sections.items():
            count    = section_counts[sid]
            capacity = sec['capacity']
            occ_pct  = round((count / capacity) * 100, 1) if capacity > 0 else 0

            section_data[sid] = {
                'name':              sec['name'],
                'people_count':      count,
                'capacity':          capacity,
                'occupancy_percent': occ_pct,
                'workers_needed':    calculate_workers_needed(count),
                'cleaning_priority': get_cleaning_priority(occ_pct),
            }

        return annotated, heatmap, section_data, total_people

    def draw_frame(self, frame, detections, section_counts):
        for sid, sec in self.sections.items():
            x1, y1, x2, y2 = sec['coords']
            color = tuple(sec['color'])
            count = section_counts.get(sid, 0)

            overlay = frame.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.rectangle(frame, (x1, y1), (x1+200, y1+32), color, -1)
            cv2.putText(frame, f"  {sid}: {count} people",
                        (x1+5, y1+22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)

        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            sid   = det['section']
            color = tuple(self.sections[sid]['color']) if sid else (180,180,180)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, det['center'], 4, color, -1)

        total = sum(section_counts.values())
        cv2.rectangle(frame, (0,0), (320,48), (0,0,0), -1)
        cv2.putText(frame, f"TOTAL PEOPLE: {total}",
                    (10,33), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
        return frame

    def generate_heatmap(self, frame, detections):
        heatmap = np.zeros(frame.shape[:2], dtype=np.float32)
        for det in detections:
            cx, cy = det['center']
            if 0 <= cy < heatmap.shape[0] and 0 <= cx < heatmap.shape[1]:
                cv2.circle(heatmap, (cx, cy), 60, 1, -1)

        heatmap = cv2.GaussianBlur(heatmap, (0,0), 30)
        heatmap = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
        heatmap = np.uint8(heatmap)
        heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        return cv2.addWeighted(frame, 0.55, heatmap_color, 0.45, 0)
