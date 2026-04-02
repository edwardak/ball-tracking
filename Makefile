PYTHON ?= python3
VIDEO ?= rgb.avi
DEVICE ?= auto
OUTPUT_DIR ?= output

# Pretrained flow (no training)
PRETRAINED_MODEL ?= yolov8n.pt
CLASS_PRETRAINED ?= sports ball

# Trained flow (custom dataset)
TRAIN_PROJECT ?= $(OUTPUT_DIR)/models
TRAIN_QUICK_NAME ?= quick
TRAIN_FULL_NAME ?= full
TRAINED_MODEL ?= $(TRAIN_PROJECT)/$(TRAIN_QUICK_NAME)/weights/best.pt
CLASS_TRAINED ?= soccerball

PRED_MIN_SPEED ?= 2.8
PRED_MAX_SPEED ?= 60
SMOOTH_ALPHA ?= 0.28

S21_DIR := $(OUTPUT_DIR)/2_1_2d_detection
S22_DIR := $(OUTPUT_DIR)/2_2_3d_detection
S23_DIR := $(OUTPUT_DIR)/2_3_trajectory_tracking
S24_DIR := $(OUTPUT_DIR)/2_4_top_view_map

.PHONY: help init-output setup train-quick train-full all-trained all-pretrained \
	2d-pretrained 3d-pretrained trajectory-pretrained map-pretrained \
	2d-trained 3d-trained trajectory-trained map-trained clean-output

help:
	@echo "Targets:"
	@echo "  make all-pretrained VIDEO=rgb.avi DEVICE=auto"
	@echo "  make all-trained VIDEO=rgb.avi DEVICE=auto"
	@echo "  make train-quick | train-full | 2d-pretrained | trajectory-pretrained | 3d-pretrained | map-pretrained"
	@echo "  make 2d-trained | trajectory-trained | 3d-trained | map-trained"
	@echo "  make clean-output"

init-output:
	mkdir -p $(S21_DIR) $(S22_DIR) $(S23_DIR) $(S24_DIR) $(OUTPUT_DIR)/models

setup:
	$(PYTHON) -m venv .venv
	. .venv/bin/activate && pip install -U pip ultralytics opencv-python torch torchvision torchaudio

train-quick: init-output
	$(PYTHON) start_training.py \
		--model yolov8n.pt \
		--epochs 10 \
		--imgsz 512 \
		--batch 16 \
		--device $(DEVICE) \
		--project $(TRAIN_PROJECT) \
		--name $(TRAIN_QUICK_NAME) \
		--exist-ok

train-full: train-quick
	$(PYTHON) start_training.py \
		--model $(TRAIN_PROJECT)/$(TRAIN_QUICK_NAME)/weights/best.pt \
		--epochs 100 \
		--imgsz 640 \
		--batch 16 \
		--device $(DEVICE) \
		--project $(TRAIN_PROJECT) \
		--name $(TRAIN_FULL_NAME) \
		--exist-ok

2d-pretrained: init-output
	$(PYTHON) track_ball_video.py \
		--model $(PRETRAINED_MODEL) \
		--source $(VIDEO) \
		--output $(S21_DIR)/ball_detection_2d.avi \
		--class "$(CLASS_PRETRAINED)" \
		--conf 0.20 \
		--device $(DEVICE) \
		--trail-length 1 \
		--trail-thickness 1 \
		--predict-steps 0

trajectory-pretrained: init-output
	$(PYTHON) track_ball_video.py \
		--model $(PRETRAINED_MODEL) \
		--source $(VIDEO) \
		--output $(S23_DIR)/ball_trajectory_overlay.avi \
		--class "$(CLASS_PRETRAINED)" \
		--conf 0.20 \
		--device $(DEVICE) \
		--trail-length 40 \
		--trail-thickness 3 \
		--predict-steps 15 \
		--predict-thickness 2 \
		--predict-min-speed $(PRED_MIN_SPEED) \
		--predict-max-speed $(PRED_MAX_SPEED) \
		--center-smooth-alpha $(SMOOTH_ALPHA)

3d-pretrained: init-output
	$(PYTHON) estimate_ball_3d.py \
		--model $(PRETRAINED_MODEL) \
		--source $(VIDEO) \
		--class-name "$(CLASS_PRETRAINED)" \
		--output-csv $(S22_DIR)/ball_3d_estimation.csv \
		--device $(DEVICE) \
		--ball-diameter-m 0.22 \
		--save-overlay \
		--overlay-output $(S22_DIR)/ball_3d_overlay.avi

map-pretrained: 3d-pretrained
	$(PYTHON) generate_top_view_map.py \
		--source $(VIDEO) \
		--ball-csv $(S22_DIR)/ball_3d_estimation.csv \
		--output-video $(S24_DIR)/top_view_map.avi \
		--output-csv $(S24_DIR)/top_view_positions.csv

all-pretrained: 2d-pretrained trajectory-pretrained map-pretrained

2d-trained: init-output
	$(PYTHON) track_ball_video.py \
		--model $(TRAINED_MODEL) \
		--source $(VIDEO) \
		--output $(S21_DIR)/ball_detection_2d.avi \
		--class "$(CLASS_TRAINED)" \
		--conf 0.25 \
		--device $(DEVICE) \
		--trail-length 1 \
		--trail-thickness 1 \
		--predict-steps 0

trajectory-trained: init-output
	$(PYTHON) track_ball_video.py \
		--model $(TRAINED_MODEL) \
		--source $(VIDEO) \
		--output $(S23_DIR)/ball_trajectory_overlay.avi \
		--class "$(CLASS_TRAINED)" \
		--conf 0.25 \
		--device $(DEVICE) \
		--trail-length 40 \
		--trail-thickness 3 \
		--predict-steps 15 \
		--predict-thickness 2 \
		--predict-min-speed $(PRED_MIN_SPEED) \
		--predict-max-speed $(PRED_MAX_SPEED) \
		--center-smooth-alpha $(SMOOTH_ALPHA)

3d-trained: init-output
	$(PYTHON) estimate_ball_3d.py \
		--model $(TRAINED_MODEL) \
		--source $(VIDEO) \
		--class-name "$(CLASS_TRAINED)" \
		--output-csv $(S22_DIR)/ball_3d_estimation.csv \
		--device $(DEVICE) \
		--ball-diameter-m 0.22 \
		--save-overlay \
		--overlay-output $(S22_DIR)/ball_3d_overlay.avi

map-trained: 3d-trained
	$(PYTHON) generate_top_view_map.py \
		--source $(VIDEO) \
		--ball-csv $(S22_DIR)/ball_3d_estimation.csv \
		--output-video $(S24_DIR)/top_view_map.avi \
		--output-csv $(S24_DIR)/top_view_positions.csv

all-trained: train-full 2d-trained trajectory-trained map-trained

clean-output:
	rm -rf $(OUTPUT_DIR)
