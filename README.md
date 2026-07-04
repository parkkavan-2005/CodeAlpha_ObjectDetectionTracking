\# CodeAlpha - Object Detection and Tracking



\## Project Overview

This project is an Object Detection and Tracking system developed as part of the CodeAlpha Artificial Intelligence Internship.



The application uses YOLOv8 for object detection and a centroid-based tracking algorithm to assign unique IDs to detected objects in real-time video streams.



\## Features

\- Real-time object detection using YOLOv8

\- Object tracking with unique IDs

\- Supports webcam or video file input

\- Bounding boxes, labels, confidence scores, and tracking IDs

\- Optional output video saving



\## Technologies Used

\- Python

\- OpenCV

\- Ultralytics YOLOv8

\- NumPy



\## Project Structure

```bash

CodeAlpha\_ObjectDetectionTracking/

│

├── app.py

├── tracker.py

├── requirements.txt

├── README.md

│

├── input/

│   └── sample\_video.mp4

│

└── output/

&#x20;   └── output\_video.mp4

