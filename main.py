import cv2
import time
import os
from ultralytics import YOLO

# Load your custom plate model and video
model = YOLO("best.pt")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

# --- FOLDER SETUP ---
# Create the 'license_plates' folder if it doesn't already exist
OUTPUT_FOLDER = 'license_plates'
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

vehicle_memory = {}

# --- CAPTURE SETTINGS ---
CAPTURE_LIMIT = 4       # Changed to 4 photos per plate
CAPTURE_DELAY = 0.3     # Seconds to wait between taking photos

print("VisionPark Multi-Capture Active... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run inference with object tracking enabled
    # Removed classes=[2] so it tracks your custom license plate classes
    results = model.track(frame, persist=True)
    
    for result in results:
        boxes = result.boxes
        
        # Check if IDs were assigned in this frame
        if boxes.id is not None:
            for box, track_id in zip(boxes.xyxy, boxes.id):
                
                # Convert coordinates and ID
                x1, y1, x2, y2 = map(int, box)
                track_id = int(track_id)
                current_time = time.time()
                
                # 1. If this is a brand new plate, add it to our memory dictionary
                if track_id not in vehicle_memory:
                    vehicle_memory[track_id] = {'count': 0, 'last_time': 0.0}
                    
                # Get the current stats for this specific plate
                stats = vehicle_memory[track_id]
                
                # 2. Check if we still need more pictures (Count is less than 4)
                if stats['count'] < CAPTURE_LIMIT:
                    
                    # 3. Check if enough time has passed since the last picture
                    if (current_time - stats['last_time']) >= CAPTURE_DELAY:
                        
                        # Time to take a picture! Crop the frame to just the plate.
                        cropped_plate = frame[y1:y2, x1:x2]
                        
                        # Generate filename and the new folder path
                        timestamp = int(current_time * 1000)
                        shot_number = stats['count'] + 1
                        filename = f"plate_id{track_id}_shot{shot_number}_{timestamp}.jpg"
                        
                        # Join the folder name and file name together safely
                        filepath = os.path.join(OUTPUT_FOLDER, filename)
                        
                        # Save the image into the 'license_plates' folder
                        cv2.imwrite(filepath, cropped_plate)
                        print(f"Captured {shot_number}/{CAPTURE_LIMIT} for Plate ID {track_id}")
                        
                        # Update the memory dictionary
                        stats['count'] += 1
                        stats['last_time'] = current_time

                # Draw a rectangle and the ID on the main frame
                color = (0, 255, 0) # Green means it's still capturing
                if stats['count'] >= CAPTURE_LIMIT:
                    color = (255, 0, 0) # Blue means capture complete
                    
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"ID: {track_id} ({stats['count']}/{CAPTURE_LIMIT})", 
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Display the main video feed
    cv2.imshow("VisionPark Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()