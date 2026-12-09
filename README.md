# AI-Powered Smart Classroom Analyzer

![Python](https://img.shields.io/badge/Python-3-blue) ![YOLO11](https://img.shields.io/badge/YOLO11-Object%20%26%20Pose-purple) ![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green) ![Gradio](https://img.shields.io/badge/Gradio-Dashboard-orange)

## Overview

An AI-powered computer vision application that analyzes classroom images and recorded videos to generate visual annotations and classroom-level statistics. It combines YOLO11 object detection, human pose estimation, traditional image processing and motion analysis to estimate classroom occupancy and observable participation indicators.

The project provides an interactive Gradio dashboard and is implemented in a Google Colab notebook.

## Objectives

- Detect people and objects in classroom scenes.
- Estimate student candidates and people within a configured teacher zone.
- Identify occupied and vacant seats using configurable spatial regions.
- Identify raised hands and approximate standing posture.
- Analyze classroom motion over time and generate downloadable reports.

## Key Features

| Feature | Description |
| --- | --- |
| Person detection | Detects people and their bounding boxes using YOLO11 Pose. |
| Object detection | Counts recognized object classes using pretrained YOLO11. |
| Pose estimation | Uses shoulder and wrist keypoints to identify raised hands. |
| Seat occupancy | Estimates occupied and vacant seats using configured regions. |
| Teacher-zone analysis | Classifies people by their position relative to the teacher zone. |
| Image preprocessing | Resizing and optional CLAHE contrast enhancement. |
| Traditional computer vision | Includes grayscale conversion, Gaussian blur and Canny edge detection utilities. |
| Video analysis | Samples recorded video frames at configurable intervals. |
| Motion analysis | Uses Farneback optical flow to estimate overall image motion. |
| Interactive dashboard | Gradio interface for image and video uploads, annotated outputs and CSV reports. |

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python | Core programming language |
| Ultralytics YOLO11 (`yolo11n.pt`) | General object detection |
| Ultralytics YOLO11 Pose (`yolo11n-pose.pt`) | Person detection and body keypoint estimation |
| OpenCV | Image preprocessing, annotations, video processing and optical flow |
| PyTorch | Model execution and GPU availability detection |
| NumPy | Numerical and array operations |
| Pandas | Tabular analysis and CSV report generation |
| Matplotlib | Image visualization and time-series charts |
| Gradio | Interactive web interface |
| Google Colab | Notebook execution environment |

## System Workflow

```mermaid
flowchart TD
    A[Upload classroom image or video] --> B[Frame extraction and preprocessing]
    B --> C[YOLO11 object detection]
    B --> D[YOLO11 pose estimation]
    C --> E[Object counts]
    D --> F[Person and activity analysis]
    F --> G[Teacher zone and seat occupancy]
    E --> H[Annotated frame and summary]
    G --> H
    H --> I[Image results and Gradio dashboard]
    H --> J[Video sampling and motion analysis]
    J --> K[Annotated video, CSV and charts]
```

## Implementation Modules

1. **Preprocessing:** Resizes frames to a maximum width of 1280 pixels while preserving aspect ratio. Optional CLAHE improves local contrast. Separate utilities demonstrate grayscale, Gaussian blur and Canny edge detection.
2. **Object detection:** YOLO11 identifies supported object classes and aggregates counts.
3. **Human pose estimation:** YOLO11 Pose extracts body keypoints. A wrist above its corresponding shoulder, with sufficient keypoint confidence, is treated as a raised-hand indicator.
4. **Spatial analysis:** Person bounding-box centers are compared with normalized teacher and seat regions. A bounding-box height-to-width ratio above 1.7 provides a rough standing indicator when activity is otherwise unclear.
5. **Video and motion analysis:** Models run on sampled frames (one-second intervals by default). Farneback optical flow estimates motion between sampled grayscale frames.
6. **Reporting and dashboard:** Results are displayed as annotated images, summary tables, time-series plots and downloadable CSV files through notebook cells and a Gradio interface.

## Getting Started

### Prerequisites

- Google account and access to [Google Colab](https://colab.research.google.com/).
- Internet access for dependency installation and pretrained model downloads.
- Classroom image or recorded video with appropriate permission to process it.
- GPU runtime recommended for faster inference; CPU execution is supported.

### Installation and Execution

1. Download or clone this repository using its GitHub **Code** menu.
2. Open Google Colab and upload `Smart Classroom Analyzer.ipynb` using **File > Upload notebook**.
3. Optionally select **Runtime > Change runtime type > GPU**.
4. Run the installation cell:

   ```python
   %pip install -q ultralytics opencv-python-headless numpy matplotlib pandas gradio
   ```

   PyTorch is supplied by the Colab runtime.

5. Run the model initialization and function definition cells. The pretrained YOLO11 weights are downloaded automatically if unavailable locally.
6. Configure the classroom regions before running analysis.
7. Run the image or video analysis cells and upload the requested media. Alternatively, execute the Gradio dashboard cell after the required functions and models are initialized.

### Classroom Configuration

Regions use normalized coordinates `(x1, y1, x2, y2)` between 0 and 1. Adjust them to match the camera view.

```python
TEACHER_ZONE = (0.30, 0.05, 0.70, 0.40)

# Example seat regions; replace with actual seat locations.
SEAT_ZONES = [
    (0.10, 0.45, 0.22, 0.65),
    (0.25, 0.45, 0.37, 0.65),
    (0.40, 0.45, 0.52, 0.65),
]

PERSON_CONFIDENCE = 0.35
OBJECT_CONFIDENCE = 0.35
```

The original notebook leaves `SEAT_ZONES` empty. Seat occupancy statistics require manual configuration for each classroom view.

## Outputs

### Image Analysis

- Annotated classroom image with person bounding boxes, activity labels and configured zones.
- People detected, student candidates and teacher-zone candidates.
- Configured, occupied and vacant seat counts.
- Raised-hand count and percentage indicator.
- Object counts and tabular reports.

### Video Analysis

- `classroom_analyzed.mp4` — annotated video holding the most recent analyzed frame between samples.
- `classroom_report.csv` — timestamped classroom metrics, object counts and mean optical flow.
- Time-series charts for people detected, raised-hand percentage and overall image motion.

Both generated files are saved under `/content/` in Colab.

### Gradio Dashboard

The dashboard contains two tabs: **Image Analysis** for annotated images and JSON summaries, and **Video Analysis** for annotated videos and downloadable CSV reports.

The notebook launches Gradio with `share=True`. For private classroom media, avoid public sharing and use an appropriately secured environment.

## Repository Structure

```text
.
├── Smart Classroom Analyzer.ipynb  # Complete implementation
└── README.md                      # Project documentation
```

## Limitations

- This implementation uses object detection and pose estimation, not pixel-level semantic or instance segmentation.
- Teacher and student labels are location-based candidates, not verified identities or attendance records.
- Raised hands and standing posture are heuristic estimates, not reliable measures of attention or learning.
- The current raised-hand percentage divides raised-hand detections across all people by student candidates; it may exceed 100% and should not be treated as a validated engagement score.
- Accuracy depends on camera angle, lighting, occlusion and the pretrained model's supported classes.
- Optical flow measures image motion, which may include camera movement.
- Video inference is sampled rather than continuous; short events may be missed.
- No benchmark accuracy or real-time performance guarantee is established by the implementation.

## Future Enhancements

- Classroom-specific model fine-tuning and quantitative evaluation.
- Automatic seat-region detection and calibration.
- Multi-person tracking for more consistent video statistics.
- Student-only raised-hand metrics with validated denominators.
- Optional instance segmentation for pixel-level scene analysis.
- Privacy-preserving local deployment and anonymization.

## Responsible Use

Process classroom media only with appropriate authorization and consent. Avoid uploading identifiable student footage to public repositories or public dashboard links. Use the generated statistics as descriptive indicators rather than for individual grading, disciplinary decisions or automated judgments about student engagement.

## Acknowledgements

- [Ultralytics YOLO](https://docs.ultralytics.com/)
- [OpenCV](https://opencv.org/)
- [PyTorch](https://pytorch.org/)
- [Gradio](https://www.gradio.app/)
- [Google Colab](https://colab.research.google.com/)

## License

A project license has not yet been specified. Review the applicable licenses of the pretrained models and dependencies before redistribution or commercial deployment.
