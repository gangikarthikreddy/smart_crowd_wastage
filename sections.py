# sections.py
import json
import os

DEFAULT_SECTIONS = {
    "A": {"name": "Section A - North Stand", "coords": [0,   0,   640, 360], "capacity": 100, "color": [255, 0,   0  ]},
    "B": {"name": "Section B - South Stand", "coords": [640, 0,   1280,360], "capacity": 120, "color": [0,   255, 0  ]},
    "C": {"name": "Section C - East Stand",  "coords": [0,   360, 640, 720], "capacity": 80,  "color": [0,   0,   255]},
    "D": {"name": "Section D - West Stand",  "coords": [640, 360, 1280,720], "capacity": 90,  "color": [255, 255, 0  ]},
}

SECTIONS_FILE = 'sections_config.json'

def load_sections():
    if os.path.exists(SECTIONS_FILE):
        with open(SECTIONS_FILE, 'r') as f:
            return json.load(f)
    return DEFAULT_SECTIONS.copy()

def save_sections(sections):
    with open(SECTIONS_FILE, 'w') as f:
        json.dump(sections, f, indent=2)

def get_section_for_person(cx, cy, sections):
    for sec_id, sec in sections.items():
        x1, y1, x2, y2 = sec['coords']
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            return sec_id
    return None

def calculate_workers_needed(people_count):
    if people_count == 0:
        return 0
    return max(1, round(people_count / 20))

def get_cleaning_priority(occupancy_percent):
    if occupancy_percent >= 80:
        return "HIGH"
    elif occupancy_percent >= 50:
        return "MEDIUM"
    else:
        return "LOW"