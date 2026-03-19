# app.py - Jetson version
from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_socketio import SocketIO
import cv2
import os
import base64
import threading
import time
from detector import CrowdDetector
from sections import load_sections, save_sections, DEFAULT_SECTIONS

app = Flask(__name__)
app.config['SECRET_KEY'] = 'smartcrowd123'

# Allow connections from any device on network (mobile, laptop)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

UPLOAD_FOLDER = 'uploads'
RESULT_FOLDER = 'results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Auto-detect: use TensorRT if available
MODEL_PATH   = 'best.engine' if os.path.exists('best.engine') else 'best.pt'
detector     = CrowdDetector(model_path=MODEL_PATH)

camera       = None
is_streaming = False
show_heatmap = False
latest_frame = None
camera_lock  = threading.Lock()
cameraSource = 0   # USB camera on Jetson

def img_to_base64(img):
    _, buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buffer).decode('utf-8')

# ─────────────────────────────────────────────────────────────
# CAMERA THREAD - USB Camera
# ─────────────────────────────────────────────────────────────
def camera_stream_thread():
    global camera, is_streaming, show_heatmap, latest_frame

    print(f"📹 Opening USB camera (index {cameraSource})...")

    # Try GStreamer pipeline first for Jetson (better performance)
    gst_pipeline = (
        f"v4l2src device=/dev/video{cameraSource} ! "
        "video/x-raw, width=1280, height=720, framerate=30/1 ! "
        "videoconvert ! video/x-raw, format=BGR ! appsink"
    )

    camera = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)

    # Fallback to regular OpenCV if GStreamer fails
    if not camera.isOpened():
        print("⚠️ GStreamer failed, trying standard OpenCV...")
        camera = cv2.VideoCapture(cameraSource)

    if not camera.isOpened():
        print("❌ Could not open USB camera")
        is_streaming = False
        socketio.emit('camera_error', {
            'message': 'Cannot open USB camera. Check connection and try index 0 or 1.'
        })
        return

    ret, test = camera.read()
    if not ret:
        print("❌ Camera opened but cannot read frames")
        is_streaming = False
        camera.release()
        socketio.emit('camera_error', {'message': 'USB camera connected but cannot read.'})
        return

    print("✅ USB Camera working!")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    camera.set(cv2.CAP_PROP_FPS, 30)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    fail_count  = 0
    frame_count = 0

    while is_streaming:
        ret, frame = camera.read()

        if not ret:
            fail_count += 1
            if fail_count >= 10:
                socketio.emit('camera_error', {'message': 'USB camera disconnected'})
                break
            time.sleep(0.1)
            continue

        fail_count   = 0
        frame_count += 1

        # Process every frame (TensorRT is fast enough on Jetson)
        try:
            annotated, heatmap, section_data, total = detector.detect_and_count(frame)
            display_frame = heatmap if show_heatmap else annotated

            # Lower quality for mobile streaming (saves bandwidth)
            _, buffer    = cv2.imencode('.jpg', display_frame,
                                        [cv2.IMWRITE_JPEG_QUALITY, 65])
            frame_base64 = base64.b64encode(buffer).decode('utf-8')

            with camera_lock:
                latest_frame = {
                    'frame':        frame_base64,
                    'total_people': total,
                    'sections':     section_data,
                    'timestamp':    time.strftime('%H:%M:%S'),
                    'fps':          frame_count  # for monitoring
                }

            socketio.emit('camera_update', latest_frame)

        except Exception as e:
            print(f"⚠️ Detection error: {e}")

        # Jetson can handle 15-20 FPS with TensorRT
        time.sleep(0.067)  # ~15 FPS

    is_streaming = False
    if camera:
        camera.release()
    print("📹 USB Camera released")

# ─────────────────────────────────────────────────────────────
# IMAGE MODE ROUTES
# ─────────────────────────────────────────────────────────────
@app.route('/')
def index():
    images = [f for f in os.listdir(UPLOAD_FOLDER)
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    return render_template('index.html', existing_images=images)

@app.route('/api/upload_and_detect', methods=['POST'])
def upload_and_detect():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    file     = request.files['image']
    img_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(img_path)
    return run_detection(img_path, file.filename)

@app.route('/api/detect_existing', methods=['POST'])
def detect_existing():
    filename = request.json.get('filename')
    img_path = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(img_path):
        return jsonify({'error': 'File not found'}), 404
    return run_detection(img_path, filename)

def run_detection(img_path, filename):
    frame = cv2.imread(img_path)
    if frame is None:
        return jsonify({'error': 'Could not read image'}), 400
    annotated, heatmap, section_data, total = detector.detect_and_count(frame)
    result_name  = f"result_{filename}"
    heatmap_name = f"heatmap_{filename}"
    cv2.imwrite(os.path.join(RESULT_FOLDER, result_name),  annotated)
    cv2.imwrite(os.path.join(RESULT_FOLDER, heatmap_name), heatmap)
    return jsonify({
        'total_people':  total,
        'section_data':  section_data,
        'annotated_img': img_to_base64(annotated),
        'heatmap_img':   img_to_base64(heatmap),
        'result_file':   result_name,
        'heatmap_file':  heatmap_name,
    })

@app.route('/api/detect_batch', methods=['POST'])
def detect_batch():
    images = [f for f in os.listdir(UPLOAD_FOLDER)
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not images:
        return jsonify({'error': 'No images found'}), 400
    batch_results = []
    for filename in images:
        frame = cv2.imread(os.path.join(UPLOAD_FOLDER, filename))
        if frame is None:
            continue
        annotated, heatmap, section_data, total = detector.detect_and_count(frame)
        result_name  = f"result_{filename}"
        heatmap_name = f"heatmap_{filename}"
        cv2.imwrite(os.path.join(RESULT_FOLDER, result_name),  annotated)
        cv2.imwrite(os.path.join(RESULT_FOLDER, heatmap_name), heatmap)
        batch_results.append({
            'filename': filename, 'total_people': total,
            'section_data': section_data, 'result_file': result_name,
        })
    return jsonify({'results': batch_results, 'total_images': len(batch_results)})

# ─────────────────────────────────────────────────────────────
# CAMERA MODE ROUTES
# ─────────────────────────────────────────────────────────────
@app.route('/api/start_camera', methods=['POST'])
def start_camera():
    global camera, is_streaming, cameraSource

    if is_streaming:
        return jsonify({'status': 'already running'})

    data   = request.json or {}
    source = data.get('source', 0)

    if isinstance(source, str) and source.isdigit():
        source = int(source)

    cameraSource = source
    is_streaming = True

    t = threading.Thread(target=camera_stream_thread, daemon=True)
    t.start()

    return jsonify({'status': 'started', 'source': cameraSource})

@app.route('/api/stop_camera', methods=['POST'])
def stop_camera():
    global is_streaming
    is_streaming = False
    return jsonify({'status': 'stopped'})

@app.route('/api/toggle_heatmap', methods=['POST'])
def toggle_heatmap():
    global show_heatmap
    show_heatmap = not show_heatmap
    return jsonify({'heatmap': show_heatmap})

@app.route('/api/jetson_info', methods=['GET'])
def jetson_info():
    """Return Jetson system info for dashboard."""
    try:
        # GPU temperature
        with open('/sys/devices/virtual/thermal/thermal_zone1/temp') as f:
            gpu_temp = int(f.read()) / 1000

        # CPU temperature
        with open('/sys/devices/virtual/thermal/thermal_zone0/temp') as f:
            cpu_temp = int(f.read()) / 1000

        return jsonify({
            'gpu_temp': f"{gpu_temp:.1f}°C",
            'cpu_temp': f"{cpu_temp:.1f}°C",
            'model':    MODEL_PATH,
            'streaming': is_streaming
        })
    except:
        return jsonify({
            'gpu_temp':  'N/A',
            'cpu_temp':  'N/A',
            'model':     MODEL_PATH,
            'streaming': is_streaming
        })

# ─────────────────────────────────────────────────────────────
# SHARED ROUTES
# ─────────────────────────────────────────────────────────────
@app.route('/api/sections', methods=['GET'])
def get_sections():
    return jsonify(load_sections())

@app.route('/api/sections', methods=['POST'])
def update_sections():
    data     = request.json
    sections = load_sections()
    for sid, updates in data.items():
        if sid in sections:
            sections[sid].update(updates)
    save_sections(sections)
    detector.reload_sections()
    return jsonify({'status': 'updated'})

@app.route('/api/sections/reset', methods=['POST'])
def reset_sections():
    save_sections(DEFAULT_SECTIONS)
    detector.reload_sections()
    return jsonify({'status': 'reset'})

@app.route('/results/<filename>')
def serve_result(filename):
    return send_from_directory(RESULT_FOLDER, filename)

@app.route('/uploads/<filename>')
def serve_upload(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

if __name__ == '__main__':
    # Get Jetson IP
    import socket
    hostname    = socket.gethostname()
    jetson_ip   = socket.gethostbyname(hostname)
    print(f"\n{'='*50}")
    print(f"🏟️  Smart Crowd Wastage System")
    print(f"{'='*50}")
    print(f"📱 Open on Mobile : http://{jetson_ip}:5000")
    print(f"💻 Open on Laptop : http://{jetson_ip}:5000")
    print(f"🤖 Model          : {MODEL_PATH}")
    print(f"{'='*50}\n")

    # host='0.0.0.0' makes it accessible on ALL network devices
    socketio.run(app, debug=False, host='0.0.0.0', port=5000)
