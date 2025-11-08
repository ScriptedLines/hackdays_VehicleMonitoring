# Vehicle and License Plate Tracking

This project uses YOLOv8, PaddleOCR, and Real-ESRGAN to detect and track vehicles in a video feed. It identifies license plates, runs them through an upscaler and OCR, validates them, and logs the vehicle's track ID, license plate, and direction of travel to a CSV file.

---

## Features

* **Vehicle Detection:** Detects cars, trucks, and buses using `yolo11m.pt`.
* **License Plate Detection:** Locates license plates on vehicles using `license_plate_detector.pt`.
* **OCR:** Reads the text from license plates using PaddleOCR.
* **Super-Resolution:** Uses Real-ESRGAN to upscale blurry plates for better OCR accuracy.
* **Tracking:** Tracks individual vehicles to assign a persistent ID and determine direction (Entry/Exit).
* **Validation:** Uses Regex to filter for valid Indian license plate formats.
* **Logging:** Saves all results to `traffic_records.csv`.

---

## Setup and Installation

### 1. Download Required Files

Download all necessary models, the input video, and the `Real_ESRGAN` module from this Google Drive folder:

[**Download Files Here**](https://drive.google.com/drive/folders/1vSg2RQZtPrcy-Rgq2hnmaRKA-UYI7oNw?usp=sharing)

### 2. Organize Your Folder

Place all downloaded files and the `ocr_new.py` script in the **same directory**. 
