# VisionPark License Plate Capture

A real-time license plate detection and capture tool using a custom YOLO model and object tracking. When a license plate is detected, the system automatically crops and saves multiple photos of it to disk.

---

## How It Works

1. The script opens the default camera (index 0) and runs each frame through a custom YOLO model (`best.pt`).
2. YOLO's built-in tracker assigns a persistent ID to each detected plate across frames.
3. For every unique plate ID, the script captures up to 4 cropped images, spaced at least 0.3 seconds apart.
4. Saved images go into a `license_plates/` folder, created automatically if it does not exist.
5. A bounding box is drawn on the live feed for each detected plate:
   - Green: still collecting images
   - Blue: capture complete (all 4 shots taken)
6. Press `q` to quit.

---

## Requirements

- Python 3.8 or higher
- A webcam or connected camera
- Your trained YOLO weights file (`best.pt`) in the same directory as the script

Install dependencies:

```
pip install ultralytics opencv-python
```

---

## File Structure

```
project/
    main.py           # This script
    best.pt           # Your custom YOLO model weights
    license_plates/   # Auto-created. Captured plate images are saved here.
```

---

## Running the Script

```
python main.py
```

The live camera feed will open in a window. Detected plates are tracked and cropped images are saved automatically. Press `q` to stop.

---

## Configuration

These values are near the top of the script and can be changed:

| Variable | Default | Description |
|---|---|---|
| `CAPTURE_LIMIT` | 4 | Number of photos to save per plate |
| `CAPTURE_DELAY` | 0.3 | Minimum seconds between captures of the same plate |
| `OUTPUT_FOLDER` | `license_plates` | Folder where images are saved |

---

## Output

Each saved image is named using this format:

```
plate_id{track_id}_shot{shot_number}_{timestamp}.jpg
```

Example: `plate_id3_shot2_1714000123456.jpg`

- `track_id` is the tracker-assigned ID for that plate
- `shot_number` goes from 1 to the capture limit
- `timestamp` is milliseconds since epoch, ensuring unique filenames

---

## Notes

- The model file `best.pt` must be your own trained YOLO weights for license plate detection. The script does not use YOLO's default COCO classes.
- If you want to use a video file instead of a webcam, replace `cv2.VideoCapture(0)` with `cv2.VideoCapture("your_video.mp4")`.
- Tracking IDs reset each time the script is restarted, so plate IDs are not persistent across sessions.