# YOLO-Tracking

Real-time object detection and tracking on video, built on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) with BoT-SORT re-identification. Tracked objects can be re-consolidated when their tracker ID changes (e.g. after occlusion), cropped and saved to disk, and checked against a geofenced zone in the frame.

## Features

- **Detection + tracking** via YOLOv8/YOLO11 with BoT-SORT (with or without ReID).
- **Embedding-based re-identification**: a classification backbone extracts per-object embeddings, which are averaged over time and used to merge tracker IDs that likely belong to the same object.
- **Geofencing**: define a triangular or polygonal zone in the frame and trigger an event when a detected object's center enters it.
- **Pluggable output pipeline**: optionally save cropped images per tracked object and/or write an annotated output video.
- **Per-run logging** to a dedicated output folder.

## Project structure

| Path | Purpose |
| --- | --- |
| [tracking_demo.py](tracking_demo.py) | CLI entry point |
| [yolo_tracker.py](yolo_tracker.py) | Orchestrates model loading, tracking loop, geofence checks, and cleanup |
| [scheduler.py](scheduler.py) / [scheduled.py](scheduled.py) | Dispatches each tracked box (every `skip-frames`-th frame) to a pipeline of `Scheduled` handlers |
| [embedding_aggregator.py](embedding_aggregator.py) | Accumulates a running-average embedding per tracked object and periodically saves it |
| [consolidator.py](consolidator.py) | Background thread that compares saved embeddings by cosine similarity and merges object IDs that belong to the same object |
| [image_saver.py](image_saver.py) | Saves a cropped image of each tracked object |
| [video_writer.py](video_writer.py) | Writes the annotated frames to an `.avi` file |
| [geofence.py](geofence.py), [triangle_geofence.py](triangle_geofence.py), [polygon_geofence.py](polygon_geofence.py) | Geofence zone definition, point-in-shape checks, and drawing |
| [util.py](util.py) | Logging setup and result-plotting helpers |
| [cleanup.py](cleanup.py) | Deletes the `output/` directory |
| [trackers/](trackers/) | BoT-SORT tracker configs (with/without ReID) |
| [samples/](samples/) | Sample input videos |

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

This installs [Ultralytics](https://pypi.org/project/ultralytics/), which brings in `torch`, `opencv-python`, and `numpy` as transitive dependencies.

### 2. Model weights

The tracker loads model weights from a local `.yolo/models/` directory (gitignored, not included in the repo):

| Flag | Detection model | Classification (embedding) model |
| --- | --- | --- |
| default | `.yolo/models/yolov8n.pt` | `.yolo/models/yolov8n-cls.pt` |
| `--use-beta` | `.yolo/models/yolo11n.pt` | `.yolo/models/yolo11n-cls.pt` |

Download the matching weights from Ultralytics and place them at those paths before running.

## Usage

```bash
python tracking_demo.py --source samples/store.mp4 --preview --save-video --save-images
```

### CLI options

| Flag | Default | Description |
| --- | --- | --- |
| `--source` | `samples/store.mp4` | Input video file path |
| `--skip-frames` | `5` | Number of frames to skip between processed detections |
| `--output-path` | `output/results` | Output directory (a numeric suffix is appended if it already exists) |
| `--preview` | off | Show a live preview window (press `Esc` to stop) |
| `--save-video` | off | Write an annotated output video to the output directory |
| `--save-images` | off | Save a cropped image per tracked object |
| `--skip-consolidation` | off | Disable embedding-based ID consolidation |
| `--use-beta` | off | Use YOLO11 models instead of YOLOv8 |

On startup you'll be prompted to choose a geofence shape:

```
Choose geofence type: A for Polygon or B for Triangle:
```

You'll then be prompted to either enter vertices manually, load them from a file (polygon only), or use a default centered shape.

## Output

Each run writes to a unique folder under `output/` (e.g. `output/results`, `output/results_2`, ...):

- `<class_name>#<object_id>/` — per-object folder containing saved crops (if `--save-images`) and `representative.pt` (the aggregated embedding)
- `logs/` — per-component log files
- `output.avi` — annotated video (if `--save-video`)

Run `python cleanup.py` to delete the entire `output/` directory.

## Notes

- GPU is used automatically if CUDA is available (`torch.cuda.is_available()`), otherwise it falls back to CPU.
- The consolidator runs continuously in the background, merging object folders in-place when it determines two tracker IDs correspond to the same object.
