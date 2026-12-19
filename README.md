# People Counter Using Computer Vision

## 1. Project Overview

People Counter is a computer vision application developed using Python, OpenCV and the YOLOv8 object detection model.

The system detects people in images, recorded videos and live webcam feeds. It identifies people using bounding boxes, displays detection confidence scores and counts the number of people detected.

For video and webcam inputs, the application also integrates ByteTrack for object tracking and implements a virtual line-crossing mechanism to estimate the number of people entering and leaving an area.

Additional features include capacity monitoring, Region of Interest (ROI) filtering and a peak detection report.

## 2. Project Features

### Core Features

- **Person Detection:** Detects people using the pretrained YOLOv8 model.
- **Bounding Boxes:** Draws bounding boxes around detected people and displays their confidence scores.
- **People Counting:** Displays the number of people detected in the current frame.
- **Confidence Threshold:** Allows the detection confidence threshold to be adjusted.
- **FPS Monitoring:** Displays the processing speed in frames per second.
- **Multiple Input Modes:** Supports images, recorded videos and webcam input.
- **Output Saving:** Saves processed images and videos.
- **CSV Logging:** Records detection and counting information with timestamps.

### Additional Features

- **Line-Crossing Counter:** Uses ByteTrack to track individuals and estimate entries and exits when they cross a virtual horizontal line.
- **Capacity Alert:** Displays a warning and changes the people-count text to red when the configured maximum capacity is exceeded.
- **Region of Interest (ROI):** Allows detection and counting to be restricted to a selected rectangular area of the frame.
- **Peak Report:** Reports the highest number of people detected, average people count and time at which the highest count occurred after video or webcam processing.

## 3. Technologies Used

| Technology  | Purpose                                |
| ----------- | -------------------------------------- |
| Python      | Main programming language              |
| OpenCV      | Image and video processing             |
| YOLOv8      | Person detection                       |
| Ultralytics | YOLO model implementation              |
| ByteTrack   | Object tracking                        |
| CSV         | Recording detection and counting results |

## 4. Project Structure

```
PeopleCounter/
│
├── main.py
├── requirements.txt
├── README.md
├── CNN_RESEARCH.md
│
├── samples/
│   ├── test_image.png
│   ├── test_video.mp4
│   └── test_video1.mp4
│
└── outputs/
    └── screenshots/
        ├── image_detection.png
        └── video_detection.png
```

## 5. Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/HamidahSalako/PeopleCounter
cd PeopleCounter
```

### Step 2: Create a virtual environment

```bash
python3 -m venv venv
```

### Step 3: Activate the virtual environment

For macOS/Linux:

```bash
source venv/bin/activate
```

### Step 4: Install the dependencies

```bash
pip install -r requirements.txt
```

The YOLOv8n model weights are downloaded automatically by Ultralytics the first time the application runs if they are not already available.

## 6. Running the Application

Before running the program, open `main.py` and configure the input settings near the beginning of the file.

```python
INPUT_TYPE = "video"  # Options: "image", "video", "webcam"

IMAGE_PATH = "samples/test_image.png"
VIDEO_PATH = "samples/test_video.mp4"

# Detection confidence threshold (range: 0.0 - 1.0)
CONFIDENCE_THRESHOLD = 0.5

# Capacity alert threshold (set to None to disable)
MAX_CAPACITY = 12

# Region of Interest (ROI) as normalized frame ratios: (x1, y1, x2, y2)
# Set USE_ROI = False to count across the entire frame
USE_ROI = False
ROI_BOX = (0.2, 0.2, 0.8, 0.9)
```

### A. Image Detection

Set:

```python
INPUT_TYPE = "image"
```

Run:

```bash
python main.py
```

The application detects people in the selected image, displays bounding boxes and confidence scores, and saves the processed image and a CSV log.

### B. Video Detection

Set:

```python
INPUT_TYPE = "video"
```

Run:

```bash
python main.py
```

The application processes the video frame by frame, tracks detected people, estimates entries and exits, displays FPS and generates a peak report.

The processed video and CSV log are saved in a timestamped folder inside `outputs/`.

Press `Q` to stop video playback.

### C. Webcam Detection

Set:

```python
INPUT_TYPE = "webcam"
```

Run:

```bash
python main.py
```

The application accesses the computer's webcam and performs real-time person detection and tracking.

Press `Q` to stop the webcam feed.

## 7. Bonus Feature Configuration

### Capacity Alert

The maximum capacity can be configured using:

```python
MAX_CAPACITY = 12
```

When the number of people detected in the current frame exceeds this value, the count text changes to red and a capacity warning is displayed.

Set `MAX_CAPACITY = None` to disable the alert.

### Region of Interest (ROI)

ROI filtering can be enabled or disabled using:

```python
USE_ROI = True
```

The selected region is configured using:

```python
ROI_BOX = (0.2, 0.2, 0.8, 0.9)
```

These values represent normalized coordinates relative to the frame dimensions. The system only counts detections whose bounding-box centre falls inside the selected region when ROI filtering is enabled.

### Line-Crossing Counter

ByteTrack maintains tracking IDs across video frames. The application compares the previous and current vertical centre positions of each tracked person to estimate movement across the virtual line:

- **Top to bottom:** Entry.
- **Bottom to top:** Exit.

Occupancy is estimated by subtracting total exits from total entries.

### Peak Report

At the end of video or webcam processing, the application reports:

- Highest number of people detected in a frame.
- Average number of people detected per processed frame.
- Time at which the highest count occurred.

## 8. Detection Results

### Image Detection

![Image Detection](outputs/screenshots/image_detection.png)

### Video Detection and Tracking

![Video Detection and Tracking](outputs/screenshots/video_detection.png)

## 9. Output Files

Each image or video processing session creates a separate timestamped folder inside `outputs/`.

Depending on the input mode, the generated files include:

- Processed image or video.
- CSV log containing detection or counting information.

The video CSV records:

- Timestamp.
- Entries.
- Exits.
- Occupancy.
- People detected in the current frame.

## 10. Challenges and Solutions

**1. Detecting Only People**

The pretrained YOLOv8 model recognises multiple object classes. The application was configured to filter detections using the person class, which has class ID `0` in the COCO dataset.

**2. Maintaining Object Identities**

A person detected in consecutive frames could otherwise be counted repeatedly. ByteTrack was integrated to maintain tracking IDs across frames.

**3. Counting Entries and Exits**

A virtual horizontal line was introduced. The system compares a tracked person's previous and current centre positions to estimate whether they crossed the line.

**4. Monitoring Processing Speed**

FPS calculation was implemented to monitor how quickly the application processes video frames.

**5. Saving Detection Results**

OpenCV's video-writing functionality and Python's CSV module were used to save processed videos and counting records for later review.

**6. Restricting Detection to a Selected Area**

A configurable Region of Interest was introduced to allow the system to focus on a particular section of the frame instead of counting every detected person.

## 11. Limitations

- Tracking IDs may change when people are temporarily lost or heavily occluded.
- Line-crossing counts may be inaccurate when people move close together or cross the line repeatedly.
- Occupancy is an estimate based on detected entries and exits. It may not represent the actual number of people present when processing starts.
- Detection accuracy depends on visibility, image quality, camera angle and the confidence threshold.
- The current ROI implementation uses a rectangular region.

## 12. Potential Applications

The People Counter can be adapted for use in:

- Shopping malls (for example, tracking hourly customer entries/exits and peak hours to plan staff shifts).
- Classrooms and lecture halls.
- Offices.
- Event centres.
- Queue monitoring.
- Building entrance monitoring.

It can help estimate pedestrian movement and monitor the number of people present in an area.

## 13. Author

Developed as part of a Computer Vision training project.

**Technologies:** Python | OpenCV | YOLOv8 | ByteTrack
