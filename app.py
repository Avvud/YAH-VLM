"""
Blind Assistance Web App
Team: HamLerc

Runs Qwen2-VL on webcam frames and speaks obstacle directions aloud.
"""

from flask import Flask, render_template, Response, jsonify
import cv2, threading, time, os
from PIL import Image
from obstacle_detector import ObstacleDetector
from supabase import create_client, Client

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))

# ── supabase ────────────────────────────────────────────────────────────────
SUPABASE_URL = "https://ptchzijammeqnmmwjizg.supabase.co/"
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InB0Y2h6aWphbW1lcW5tbXdqaXpnIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzE2Mzc3MjgsImV4cCI6MjA4NzIxMzcyOH0.JlZagte22OyTm28VQs4PFb_1eSgaQS3Z92iZ39EEq3s"
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# ── globals ──────────────────────────────────────────────────────────────────
detector   = None
camera     = None
cam_lock   = threading.Lock()
frame_lock = threading.Lock()

latest_frame  = None
latest_result = {"has_obstacle": False, "objects": [], "speech": ""}
running       = False          # scanning on/off
scan_interval = 3.0            # seconds between scans


# ── helpers ──────────────────────────────────────────────────────────────────
def push_stats(result):
    """Push object counts by direction and distance to Supabase."""
    try:
        counts = {
            "left": 0, "ahead": 0, "right": 0,
            "near": 0, "far": 0
        }
        for obj in result.get("objects", []):
            # Direction counts
            d = obj.get("direction", "ahead")
            if d in counts:
                counts[d] += 1
            
            # Distance counts
            dist = obj.get("distance", "")
            if dist == "near":
                counts["near"] += 1
            elif dist == "far":
                counts["far"] += 1
        
        data = {
            "left": counts["left"],
            "ahead": counts["ahead"],
            "right": counts["right"],
            "near": counts["near"],
            "far": counts["far"]
        }
        supabase.table("object_location").insert(data).execute()
        print(f"[SUPABASE] Pushed stats: {data}")
    except Exception as e:
        print(f"[SUPABASE ERROR] {e}")


# ── init ─────────────────────────────────────────────────────────────────────
def init():
    global detector, camera
    detector = ObstacleDetector()
    camera   = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


# ── background scan thread ────────────────────────────────────────────────────
def scan_loop():
    global latest_result
    while True:
        if running and detector and latest_frame is not None:
            with frame_lock:
                frame_copy = latest_frame.copy()
            pil = Image.fromarray(cv2.cvtColor(frame_copy, cv2.COLOR_BGR2RGB))
            result = detector.detect(pil)
            result["speech"] = detector.build_speech(result)
            latest_result = result
            push_stats(result)
            print(f"[SCAN] {result}")
        time.sleep(scan_interval)

threading.Thread(target=scan_loop, daemon=True).start()


# ── video stream ──────────────────────────────────────────────────────────────
def gen_frames():
    global latest_frame
    while True:
        with cam_lock:
            ok, frame = camera.read()
        if not ok:
            time.sleep(0.05)
            continue
        with frame_lock:
            latest_frame = frame.copy()

        # overlay
        objs = latest_result.get("objects", [])
        if objs:
            cv2.rectangle(frame, (5, 5), (635, 475), (0, 0, 220), 4)
            for i, o in enumerate(objs[:4]):
                label = f"{o['name']} — {o['direction']}"
                cv2.putText(frame, label, (15, 40 + i * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 220), 2)
        else:
            cv2.putText(frame, "CLEAR", (15, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 80), 2)

        _, buf = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')


# ── routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/scan', methods=['POST'])
def scan_now():
    """On-demand single scan (used by the UI button)."""
    global latest_result
    if not detector or latest_frame is None:
        return jsonify({"error": "Not ready"}), 200
    with frame_lock:
        frame_copy = latest_frame.copy()
    pil    = Image.fromarray(cv2.cvtColor(frame_copy, cv2.COLOR_BGR2RGB))
    result = detector.detect(pil)
    result["speech"] = detector.build_speech(result)
    latest_result = result
    push_stats(result)
    return jsonify(result)

@app.route('/status')
def status():
    return jsonify({**latest_result, "running": running})

@app.route('/toggle', methods=['POST'])
def toggle():
    global running
    running = not running
    return jsonify({"running": running})


# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 60)
    print("  BLIND ASSISTANCE — Qwen2-VL Obstacle Detection")
    print("  http://localhost:5000")
    print("=" * 60)
    init()
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)