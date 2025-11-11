"""
Vehicle detection from video.

Usage:
  - If you have MobileNet-SSD model files, place them in a folder and pass --model-dir.
  - Otherwise the script will fallback to motion-based detection (background subtraction).

Example:
  python 3333.py --video input.mp4 --model-dir ./models --output out.mp4

Contract:
  - Inputs: video file path or webcam (0), optional model directory with MobileNet-SSD Caffe files
  - Outputs: display annotated video and optional saved output video
  - Error modes: missing dependencies (cv2), missing model files (fallback to motion detection)

"""

from __future__ import annotations

import argparse
import os
import time
from typing import Optional, Tuple, List

import numpy as np

try:
	import cv2
except Exception as e:
	raise SystemExit("OpenCV is required. Install with: python -m pip install opencv-python")


MOBILE_NET_CLASSES = [
	"background", "aeroplane", "bicycle", "bird", "boat",
	"bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
	"dog", "horse", "motorbike", "person", "pottedplant",
	"sheep", "sofa", "train", "tvmonitor"
]


def load_dnn_model(model_dir: str) -> Optional[cv2.dnn_Net]:
	"""Try to load MobileNet-SSD model files from model_dir.

	Expects files named `MobileNetSSD_deploy.prototxt` and `MobileNetSSD_deploy.caffemodel`.
	"""
	prototxt = os.path.join(model_dir, "MobileNetSSD_deploy.prototxt")
	caffemodel = os.path.join(model_dir, "MobileNetSSD_deploy.caffemodel")
	if not os.path.exists(prototxt) or not os.path.exists(caffemodel):
		return None
	net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)
	return net


def detect_with_dnn(frame: np.ndarray, net: cv2.dnn_Net, conf_threshold: float = 0.5) -> List[Tuple[int, int, int, int, float, str]]:
	"""Run DNN detection and return list of (x, y, w, h, conf, label) for detected cars.
	Only returns detections where the class is 'car'.
	"""
	(h, w) = frame.shape[:2]
	blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)
	net.setInput(blob)
	detections = net.forward()
	results = []
	for i in range(detections.shape[2]):
		confidence = float(detections[0, 0, i, 2])
		if confidence < conf_threshold:
			continue
		idx = int(detections[0, 0, i, 1])
		if idx >= len(MOBILE_NET_CLASSES):
			continue
		label = MOBILE_NET_CLASSES[idx]
		if label != "car":
			continue
		box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
		(startX, startY, endX, endY) = box.astype("int")
		x, y, bw, bh = startX, startY, endX - startX, endY - startY
		results.append((x, y, bw, bh, confidence, label))
	return results


def detect_with_motion(frame: np.ndarray, back_sub: cv2.BackgroundSubtractor, min_area: int = 500) -> List[Tuple[int, int, int, int, float, str]]:
	"""Detect moving objects via background subtraction. Returns boxes with label 'vehicle'.
	The confidence value here is a rough proxy (area normalized).
	"""
	mask = back_sub.apply(frame)
	# clean up the mask
	_, th = cv2.threshold(mask, 254, 255, cv2.THRESH_BINARY)
	kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
	th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
	th = cv2.morphologyEx(th, cv2.MORPH_DILATE, kernel, iterations=2)
	contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	results = []
	for c in contours:
		area = cv2.contourArea(c)
		if area < min_area:
			continue
		x, y, w, h = cv2.boundingRect(c)
		confidence = min(1.0, area / (frame.shape[0] * frame.shape[1]))
		results.append((x, y, w, h, float(confidence), "vehicle"))
	return results


def draw_results(frame: np.ndarray, detections: List[Tuple[int, int, int, int, float, str]]) -> None:
	for (x, y, w, h, conf, label) in detections:
		color = (0, 255, 0) if label in ("car", "vehicle") else (0, 128, 255)
		cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
		text = f"{label}: {conf:.2f}"
		cv2.putText(frame, text, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def open_video_source(source: str) -> cv2.VideoCapture:
	# accept '0' as webcam
	if source.isdigit():
		idx = int(source)
		cap = cv2.VideoCapture(idx)
	else:
		cap = cv2.VideoCapture(source)
	if not cap.isOpened():
		raise SystemExit(f"Could not open video source: {source}")
	return cap


def main() -> None:
	parser = argparse.ArgumentParser(description="Vehicle detection from video (DNN or motion fallback)")
	parser.add_argument("--video", default="0", help="Path to video file or webcam index (default 0)")
	parser.add_argument("--model-dir", default="models", help="Directory containing MobileNet-SSD Caffe model files")
	parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold for DNN (default 0.5)")
	parser.add_argument("--min-area", type=int, default=900, help="Minimum contour area for motion detection")
	parser.add_argument("--output", default=None, help="Optional output video file to save results")
	args = parser.parse_args()

	net = None
	if os.path.isdir(args.model_dir):
		net = load_dnn_model(args.model_dir)
		if net is not None:
			print(f"Loaded DNN model from {args.model_dir}")
		else:
			print(f"Model files not found in {args.model_dir}. Falling back to motion detection.")
	else:
		print(f"Model directory {args.model_dir} not found. Falling back to motion detection.")

	cap = open_video_source(args.video)

	writer = None
	if args.output:
		fourcc = cv2.VideoWriter_fourcc(*"mp4v")
		fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
		w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
		h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
		writer = cv2.VideoWriter(args.output, fourcc, fps, (w, h))

	back_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)

	prev_time = time.time()
	frame_count = 0
	try:
		while True:
			grabbed, frame = cap.read()
			if not grabbed:
				break

			frame_count += 1
			detections = []
			if net is not None:
				try:
					detections = detect_with_dnn(frame, net, conf_threshold=args.conf)
				except Exception as e:
					# if DNN fails for some reason, fallback to motion
					detections = detect_with_motion(frame, back_sub, min_area=args.min_area)
			else:
				detections = detect_with_motion(frame, back_sub, min_area=args.min_area)

			draw_results(frame, detections)

			# FPS
			now = time.time()
			elapsed = now - prev_time
			if elapsed >= 1.0:
				fps = frame_count / elapsed
				prev_time = now
				frame_count = 0
			else:
				fps = None

			if fps:
				cv2.putText(frame, f"FPS: {fps:.2f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

			cv2.imshow("Vehicle Detection", frame)
			if writer is not None:
				writer.write(frame)

			key = cv2.waitKey(1) & 0xFF
			if key == ord("q"):
				break

	finally:
		cap.release()
		if writer is not None:
			writer.release()
		cv2.destroyAllWindows()


if __name__ == "__main__":
	main()
