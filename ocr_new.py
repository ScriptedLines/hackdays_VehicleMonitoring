import cv2
import random
from ultralytics import YOLO
import csv
import numpy as np
from Real_ESRGAN.inference_realesrgan_copy_woface import run_realesrgan
from paddleocr import PaddleOCR
import os
import google.generativeai as genai
from datetime import datetime

# -----------------------------
# CONFIGURATION
# -----------------------------
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
genai.configure(api_key="AIzaSyDPDgD9gva7Nje0AiZaSL10QexOuPm2IW8")  # <--- REPLACE WITH YOUR GEMINI API KEY

print("🚀 Initializing models...")

# --- Real-ESRGAN Upscaler ---
try:
    upscaler = run_realesrgan(gpu_id=0)
    print("✅ Real-ESRGAN loaded.")
except Exception as e:
    print(f"⚠️ Error loading upscaler: {e}\nProceeding without it.")
    upscaler = None

# --- PaddleOCR ---
print("Loading PaddleOCR...")
ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    lang='en',
)
print("✅ PaddleOCR ready.")

# --- YOLO Models ---
print("Loading YOLO models...")
yolo_vehicle = YOLO("yolo11m.pt")
yolo_lic_plate = YOLO("license_plate_detector.pt")
print("✅ YOLO models loaded.")

# --- Video Input ---
video_path = "run.mp4"
videoCap = cv2.VideoCapture(video_path)
frame_count = 0

# --- CSV Output ---
filename = "traffic_records.csv"
fields = [
    'id', 'license_plate', 'gemini_corrected_plate',
    'best_conf', 'direction', 'first_seen_frame',
    'last_seen_frame', 'best_readability', 'timestamp'
]

with open(filename, 'w', newline='') as csvfile:
    csv.writer(csvfile).writerow(fields)

vehicle_positions = {}
vehicle_data = {}

# -----------------------------
# Helper Functions
# -----------------------------

def getColours(cls_num):
    random.seed(cls_num)
    return tuple(random.randint(0, 255) for _ in range(3))


def readability_score(gray_img, ocr_conf=None):
    sharpness = cv2.Laplacian(gray_img, cv2.CV_64F).var() / 1000.0
    sharpness = min(sharpness, 1.0)
    contrast = gray_img.std() / 128.0
    contrast = min(contrast, 1.0)
    edges = cv2.Canny(gray_img, 100, 200)
    edge_density = np.sum(edges) / (edges.size * 255)
    edge_density = min(edge_density * 10, 1.0)
    conf = ocr_conf if ocr_conf is not None else 0.5
    return 0.4 * conf + 0.3 * sharpness + 0.2 * contrast + 0.1 * edge_density


def refine_with_gemini(ocr_text):
    """Use Gemini to predict the closest valid Indian number plate."""
    if not ocr_text.strip():
        return "No text"

    prompt = f"""
You are an AI assistant that corrects OCR output for vehicle number plates.
Predict the most probable valid Indian number plate that follows formats like:
DL12AB1234, HR26DQ7890, MH01CD3456, etc.
If it's unreadable, return "UNKNOWN".

OCR Text: "{ocr_text}"
"""

    try:
        model = genai.GenerativeModel("gemini-1.5-pro")
        response = model.generate_content(prompt)
        corrected = response.text.strip().replace("\n", "")
        return corrected
    except Exception as e:
        print("Gemini API Error:", e)
        return "Error"


# -----------------------------
# Main Processing Loop
# -----------------------------
print("🎥 Starting video processing...")
while True:
    ret, frame = videoCap.read()
    if not ret:
        print("✅ End of video.")
        break

    frame_count += 1
    results_vehicle = yolo_vehicle.track(frame, stream=True, classes=[1, 2, 3, 5, 6, 7],
                                         tracker="bytetrack.yaml", persist=True)
    results_lic_plate = yolo_lic_plate(frame)
    current_track_ids = set()

    for vehicle in results_vehicle:
        veh_class_names = vehicle.names
        if vehicle.boxes.id is not None:
            veh_track_ids = vehicle.boxes.id.int().cpu().tolist()
            for track_id, box in zip(veh_track_ids, vehicle.boxes):
                current_track_ids.add(track_id)
                if box.conf[0] > 0.4:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    veh_cls = int(box.cls[0])
                    veh_class_name = veh_class_names[veh_cls]
                    colour = getColours(veh_cls)

                    # --- Create/Update Vehicle Record ---
                    if track_id not in vehicle_data:
                        vehicle_data[track_id] = {
                            'license_plate': 'N/A',
                            'gemini_corrected_plate': 'N/A',
                            'best_conf': 0.0,
                            'best_readability': -1.0,
                            'direction': 'Pending',
                            'first_seen_frame': frame_count,
                            'last_seen_frame': frame_count,
                            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        }
                    else:
                        vehicle_data[track_id]['last_seen_frame'] = frame_count

                    # --- Direction Detection ---
                    cy = (y1 + y2) // 2
                    direction = "Pending"
                    if track_id in vehicle_positions:
                        prev_cy = vehicle_positions[track_id]
                        if cy > prev_cy + 5: direction = "Exit"
                        elif cy < prev_cy - 5: direction = "Entry"
                        else: direction = vehicle_data[track_id]['direction']
                    vehicle_positions[track_id] = cy
                    vehicle_data[track_id]['direction'] = direction

                    # --- License Plate Association ---
                    for lic_plate_result in results_lic_plate:
                        for lp_box in lic_plate_result.boxes:
                            if lp_box.conf[0] > 0.4:
                                x1_lp, y1_lp, x2_lp, y2_lp = map(int, lp_box.xyxy[0])
                                lp_cx, lp_cy = (x1_lp + x2_lp) // 2, (y1_lp + y2_lp) // 2
                                if x1 < lp_cx < x2 and y1 < lp_cy < y2:
                                    lic_plate_img = frame[y1_lp:y2_lp, x1_lp:x2_lp]
                                    if lic_plate_img.size == 0:
                                        continue

                                    gray_plate = cv2.cvtColor(lic_plate_img, cv2.COLOR_BGR2GRAY)
                                    img_rgb = cv2.cvtColor(lic_plate_img, cv2.COLOR_BGR2RGB)
                                    output_img = upscaler.enhance(img_rgb)[0] if upscaler else img_rgb

                                    # --- OCR ---
                                    print(f"🔍 Track {track_id}: Running OCR...")
                                    ocr_result = ocr.predict(input=output_img)
                                    avg_conf, ocr_text = 0.0, ""

                                    if ocr_result and len(ocr_result[0]["rec_texts"]) > 0:
                                        rec_texts = ocr_result[0]["rec_texts"]
                                        rec_scores = ocr_result[0]["rec_scores"]
                                        ocr_text = rec_texts[0]
                                        avg_conf = np.mean(rec_scores)
                                    else:
                                        print(f"⚠️ Track {track_id}: No text detected.")

                                    readability = readability_score(gray_plate, avg_conf)

                                    # --- If New Best Plate ---
                                    if readability > vehicle_data[track_id]['best_readability']:
                                        gemini_plate = refine_with_gemini(ocr_text)
                                        print(f"🧠 Gemini predicted: {gemini_plate}")

                                        vehicle_data[track_id].update({
                                            'license_plate': ocr_text,
                                            'gemini_corrected_plate': gemini_plate,
                                            'best_conf': avg_conf,
                                            'best_readability': readability,
                                            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                        })

                                    cv2.rectangle(frame, (x1_lp, y1_lp), (x2_lp, y2_lp), (0, 255, 0), 2)
                                    break

                    # --- Draw Vehicle Box ---
                    label = (f"ID: {track_id} | {veh_class_name} | "
                             f"Plate: {vehicle_data[track_id]['gemini_corrected_plate']} | "
                             f"{vehicle_data[track_id]['direction']}")
                    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
                    cv2.putText(frame, label, (x1, max(y1 - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)

    # --- Write Timed-Out Tracks ---
    lost_track_ids = set(vehicle_data.keys()) - current_track_ids
    tracks_to_delete = set()
    for track_id in lost_track_ids:
        if (frame_count - vehicle_data[track_id]['last_seen_frame']) > 50:
            data = vehicle_data[track_id]
            row = [
                track_id, data['license_plate'], data['gemini_corrected_plate'],
                f"{data['best_conf']:.2f}", data['direction'],
                data['first_seen_frame'], data['last_seen_frame'],
                f"{data['best_readability']:.2f}", data['timestamp']
            ]
            with open(filename, 'a', newline='') as csvfile:
                csv.writer(csvfile).writerow(row)
            tracks_to_delete.add(track_id)

    for tid in tracks_to_delete:
        vehicle_data.pop(tid, None)
        vehicle_positions.pop(tid, None)

    cv2.imshow("Vehicle and License Plate Tracking", frame)
    if cv2.waitKey(10) & 0xFF == ord("q"):
        break

# -----------------------------
# Cleanup
# -----------------------------
videoCap.release()
cv2.destroyAllWindows()

with open(filename, 'a', newline='') as csvfile:
    csvwriter = csv.writer(csvfile)
    for tid, data in vehicle_data.items():
        csvwriter.writerow([
            tid, data['license_plate'], data['gemini_corrected_plate'],
            f"{data['best_conf']:.2f}", data['direction'],
            data['first_seen_frame'], data['last_seen_frame'],
            f"{data['best_readability']:.2f}", data['timestamp']
        ])

print(f"✅ Processing complete. Results saved to {filename}")
