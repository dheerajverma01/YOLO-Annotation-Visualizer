# YOLO Annotation Visualizer

A Python tool that draws YOLO-format bounding boxes on images with class labels. This project processes images and their corresponding YOLO annotation files, draws bounding boxes with colored labels, and generates an Excel summary of the classification results.

## Features

- 📦 Draws YOLO bounding boxes on images with class labels
- 🎨 Color-coded bounding boxes for different classes
- 📊 Generates Excel summary of processed images
- 🔍 Identifies and separates images without labels
- ✅ Handles both normalized and absolute coordinate formats

## Requirements

- Python 3.6+
- OpenCV (cv2)
- pandas
- openpyxl (for Excel export)

## Installation

1. Clone this repository:
```bash
git clone <your-repo-url>
cd Rough
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Edit the paths in `Test.py` at the bottom of the file:

```python
draw_yolo_boxes_on_folder(
    images_folder=r"D:\cursor\Rough\images",
    labels_folder=r"D:\cursor\Rough\labels",
    output_folder=r"D:\cursor\Rough\output",
    missed_folder=r"D:\cursor\Rough\missed",
    preview=False
)
```

Then run:
```bash
python Test.py
```

## Project Structure

```
Rough/
├── images/          # Input images
├── labels/          # YOLO annotation files (.txt)
├── output/          # Processed images with bounding boxes
├── missed/          # Images without corresponding labels
├── Test.py          # Main script
└── image_classification_mapping.xlsx  # Generated Excel summary
```

## Class Configuration

Edit the `CLASS_NAMES` list in `Test.py` to match your classes:

```python
CLASS_NAMES = ["UP", "DTC", "UK"]
```

## Output

- Annotated images saved to the `output/` folder
- Images without labels copied to the `missed/` folder
- Excel file (`image_classification_mapping.xlsx`) with classification summary

## License

[Add your license here]

