import cv2
from ultralytics import YOLO
import time
import csv
from datetime import datetime
import os

# =====================================
# 1. INPUT CONFIGURATION
# =====================================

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


# =====================================
# 2. LOAD YOLO MODEL
# =====================================

model = YOLO("yolov8n.pt")
# Tracking and counting data
total_entries = 0
total_exits = 0
track_history = {}

# =====================================
# 3. DETECTION AND COUNTING FUNCTION
# =====================================



def detect_people(frame, use_tracking=False):

    global total_entries, total_exits, track_history

    if use_tracking:
        results = model.track(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            classes=[0],
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )
    else:
        results = model.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            classes=[0],
            verbose=False
        )

    people_count = 0

    # Define the horizontal counting line and optional Region of Interest (ROI)
    frame_height, frame_width = frame.shape[:2]
    line_y = frame_height // 2

    if USE_ROI:
        roi_x1 = int(ROI_BOX[0] * frame_width)
        roi_y1 = int(ROI_BOX[1] * frame_height)
        roi_x2 = int(ROI_BOX[2] * frame_width)
        roi_y2 = int(ROI_BOX[3] * frame_height)

        cv2.rectangle(
            frame,
            (roi_x1, roi_y1),
            (roi_x2, roi_y2),
            (255, 165, 0),
            2
        )
        cv2.putText(
            frame,
            "ROI",
            (roi_x1, max(roi_y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 165, 0),
            2
        )

    for result in results:
        for box in result.boxes:

            class_id = int(box.cls[0])

            if class_id == 0:

                confidence = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Calculate the centre of the person's bounding box
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                # Skip detections outside the ROI when ROI filtering is enabled
                if USE_ROI and not (
                    roi_x1 <= center_x <= roi_x2 and roi_y1 <= center_y <= roi_y2
                ):
                    continue

                people_count += 1

                label = f"Person: {confidence:.2f}"

                if use_tracking and box.id is not None:

                    track_id = int(box.id[0])
                    label = f"Person {track_id}: {confidence:.2f}"

                    # Check whether this person has been seen before
                    if track_id in track_history:

                        previous_y = track_history[track_id]

                        # Top to bottom = entry
                        if previous_y < line_y <= center_y:
                            total_entries += 1

                        # Bottom to top = exit
                        elif previous_y > line_y >= center_y:
                            total_exits += 1

                    # Save the person's latest position
                    track_history[track_id] = center_y

                # Draw bounding box and person label
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                label_y = max(y1 - 10, 20)
                cv2.putText(
                    frame,
                    label,
                    (x1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

    capacity_exceeded = MAX_CAPACITY is not None and people_count > MAX_CAPACITY

    if use_tracking:

        # Draw the virtual counting line
        line_start_x = roi_x1 if USE_ROI else 0
        line_end_x = roi_x2 if USE_ROI else frame_width
        cv2.line(
            frame,
            (line_start_x, line_y),
            (line_end_x, line_y),
            (0, 0, 255),
            2
        )

        # Calculate current occupancy
        current_occupancy = total_entries - total_exits

        cv2.putText(
            frame,
            f"Entries: {total_entries}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Exits: {total_exits}",
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        cv2.putText(
            frame,
            f"Occupancy: {current_occupancy}",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2
        )

        count_color = (0, 0, 255) if capacity_exceeded else (0, 255, 255)
        cv2.putText(
            frame,
            f"People in frame: {people_count}",
            (20, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            count_color,
            2
        )

        if capacity_exceeded:
            cv2.putText(
                frame,
                f"ALERT: Capacity exceeded! (Max: {MAX_CAPACITY})",
                (20, 215),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

    else:

        count_color = (0, 0, 255) if capacity_exceeded else (255, 0, 0)
        cv2.putText(
            frame,
            f"People in frame: {people_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            count_color,
            2
        )

        if capacity_exceeded:
            cv2.putText(
                frame,
                f"ALERT: Capacity exceeded! (Max: {MAX_CAPACITY})",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

    return frame, people_count


# =====================================
# 4. OUTPUT & STREAM HELPERS
# =====================================

def create_output_dir(name):
    """Create a timestamped subfolder inside outputs/ for a test run."""
    run_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(
        "outputs",
        f"{name}_{run_time}"
    )
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def run_stream(
    source,
    window_title,
    open_error,
    start_message,
    read_error=None,
    output_name=None
):
    """Run people detection, tracking, FPS display, and optional video/CSV saving."""
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(open_error)
        exit()

    output_path = None
    csv_path = None
    if output_name:
        output_dir = create_output_dir(output_name)

        output_path = os.path.join(
            output_dir,
            "processed_video.mp4"
        )
        csv_path = os.path.join(
            output_dir,
            "count_log.csv"
        )

    out = None
    if output_path:
        # Get information about the original video
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        source_fps = cap.get(cv2.CAP_PROP_FPS)

        # Use 30 FPS if the video doesn't provide a valid FPS
        if source_fps <= 0:
            source_fps = 30.0

        # Define output video settings
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(
            output_path,
            fourcc,
            source_fps,
            (frame_width, frame_height)
        )

        if not out.isOpened():
            print("Error: Could not create output video.")
            cap.release()
            exit()

    csv_file = None
    csv_writer = None
    if csv_path:
        # Create CSV log file
        csv_file = open(csv_path, mode="w", newline="")
        csv_writer = csv.writer(csv_file)

        # Write column headings
        csv_writer.writerow([
            "Timestamp",
            "Entries",
            "Exits",
            "Occupancy",
            "People_in_frame"
        ])

    print(start_message)

    frame_counts = []
    peak_count = -1
    peak_time = "N/A"
    stream_start_time = time.time()
    capacity_alert_active = False

    try:
        while True:

            # Record the time before processing starts
            start_time = time.time()

            success, frame = cap.read()

            if not success:
                if read_error:
                    print(read_error)
                break

            processed_frame, count = detect_people(
                frame,
                use_tracking=True
            )

            # Update peak report metrics
            frame_counts.append(count)
            pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            elapsed_sec = (
                pos_msec / 1000.0 if pos_msec > 0 else time.time() - stream_start_time
            )
            minutes, seconds = divmod(int(elapsed_sec), 60)
            clock_now = datetime.now().strftime("%H:%M:%S")

            if count > peak_count:
                peak_count = count
                peak_time = f"{minutes:02d}:{seconds:02d} ({clock_now})"

            # Print capacity warning when count crosses above MAX_CAPACITY
            if MAX_CAPACITY is not None and count > MAX_CAPACITY:
                if not capacity_alert_active:
                    print(
                        f"WARNING: Capacity exceeded! {count} people in frame "
                        f"(Max: {MAX_CAPACITY})."
                    )
                    capacity_alert_active = True
            else:
                capacity_alert_active = False

            # Record current counting information
            if csv_writer is not None:
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                current_occupancy = total_entries - total_exits
                csv_writer.writerow([
                    timestamp,
                    total_entries,
                    total_exits,
                    current_occupancy,
                    count
                ])

            # Calculate processing time
            end_time = time.time()
            processing_time = end_time - start_time

            # Calculate FPS
            fps = 1 / processing_time if processing_time > 0 else 0

            # Display FPS
            cv2.putText(
                processed_frame,
                f"FPS: {fps:.2f}",
                (20, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            # Save the processed frame
            if out is not None:
                out.write(processed_frame)

            cv2.imshow(
                window_title,
                processed_frame
            )

            # Press Q to stop playback
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        if out is not None:
            out.release()
        if csv_file is not None:
            csv_file.close()
        cv2.destroyAllWindows()

    if out is not None:
        print(f"Processed video saved to: {output_path}")
    if csv_file is not None:
        print(f"CSV log saved to: {csv_path}")

    if frame_counts:
        avg_count = sum(frame_counts) / len(frame_counts)
        print("\n--- Peak Report ---")
        print(f"Highest count: {peak_count}")
        print(f"Average count: {avg_count:.2f}")
        print(f"Time of highest count: {peak_time}")


def main():
    """Run the selected people counter mode (image, video, or webcam)."""
    # =====================================
    # 5. IMAGE PROCESSING
    # =====================================

    if INPUT_TYPE == "image":

        image = cv2.imread(IMAGE_PATH)

        if image is None:
            print("Error: Could not load image.")
            exit()

        # Create a unique output folder
        image_name = os.path.splitext(
            os.path.basename(IMAGE_PATH)
        )[0]
        output_dir = create_output_dir(image_name)

        # Process image
        processed_image, count = detect_people(image)

        # Save processed image
        image_output_path = os.path.join(
            output_dir,
            "processed_image.jpg"
        )
        cv2.imwrite(image_output_path, processed_image)

        # Create CSV file
        csv_path = os.path.join(
            output_dir,
            "count_log.csv"
        )
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(csv_path, mode="w", newline="") as csv_file:
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow([
                "Timestamp",
                "Image",
                "People_Count"
            ])
            csv_writer.writerow([
                timestamp,
                os.path.basename(IMAGE_PATH),
                count
            ])

        print(f"People detected: {count}")
        if MAX_CAPACITY is not None and count > MAX_CAPACITY:
            print(
                f"WARNING: Capacity exceeded! {count} people detected "
                f"(Max: {MAX_CAPACITY})."
            )
        print(f"Processed image saved to: {image_output_path}")
        print(f"CSV log saved to: {csv_path}")

        cv2.imshow("People Counter - Image", processed_image)

        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # =====================================
    # 6. VIDEO PROCESSING
    # =====================================

    elif INPUT_TYPE == "video":

        video_name = os.path.splitext(
            os.path.basename(VIDEO_PATH)
        )[0]

        run_stream(
            source=VIDEO_PATH,
            window_title="People Counter - Video",
            open_error="Error: Could not open video.",
            start_message="Processing video... Press Q to stop.",
            output_name=video_name
        )

    # =====================================
    # 7. WEBCAM PROCESSING
    # =====================================

    elif INPUT_TYPE == "webcam":

        run_stream(
            source=0,
            window_title="People Counter - Webcam",
            open_error="Error: Could not access webcam.",
            start_message="Webcam started. Press Q to stop.",
            read_error="Could not read webcam frame."
        )

    else:
        print("Invalid input type. Choose 'image', 'video', or 'webcam'.")


if __name__ == "__main__":
    main()
