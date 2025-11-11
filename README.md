# Vehicle Detection (3333)

This script detects cars from a video. It supports two modes:

- DNN mode (preferred): uses MobileNet-SSD Caffe model to detect objects and filters for `car` class.
- Motion fallback: if model files are not present, uses background subtraction and contour filtering to detect moving vehicles.

Requirements
------------

- Python 3.7+
- OpenCV

Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install opencv-python numpy
```

Using the MobileNet-SSD model (optional but more accurate)
------------------------------------------------------

Download these two files into a folder (e.g. `models/`):

- MobileNetSSD_deploy.prototxt
- MobileNetSSD_deploy.caffemodel

You can find these files online (search for "MobileNetSSD_deploy.caffemodel"). Place them in the `models` directory or point `--model-dir` to their location.

Usage
-----

```powershell
# webcam
python 3333.py --video 0

# file input, save annotated output
python 3333.py --video input.mp4 --output out.mp4 --model-dir ./models --conf 0.5
```

Press `q` to quit the display window.

Notes
-----

- If no model files are found in `--model-dir`, the script will automatically use motion detection.
- Motion detection works best with a fixed camera and relatively clean background.
