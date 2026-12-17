# AVBT-Sim2Real

**Sim2Real Dynamic Road Intersection Monitoring via Adaptive Vehicle BEV Transformation Model for the Internet of Vehicles**

Rukesh Prajapati and Amr S. El-Wakeel  
Intelligent Cyber–Physical Systems Research Laboratory, West Virginia University

*IEEE Internet of Things Journal*, 2026 | [Paper](https://doi.org/10.1109/JIOT.2026.3709220)

## Overview

This repository contains the implementation of the Adaptive Vehicle BEV Transformation (AVBT) model for estimating vehicle positions and orientations at road intersections from a single roadside camera. AVBT uses vehicle bounding boxes as prompts and learns spatial transformations to generate bird's-eye-view (BEV) vehicle masks without relying on vehicle-to-infrastructure communication.

The model is trained on paired traffic-view images and BEV masks generated using CARLA and then deployed at a corresponding real intersection without retraining the BEV model on real data.

![AVBT model architecture](assets/main_diagram.jpg)

*AVBT architecture (Fig. 5 in the [published paper](https://doi.org/10.1109/JIOT.2026.3709220), © 2026 IEEE).*

AVBT achieved a mean Dice similarity coefficient of 0.908 across three simulated intersections and approximately 25 FPS on an NVIDIA Jetson edge device, including vehicle detection. See the paper for the full evaluation.

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision
pip install -r requirements.txt
```

Note: Fine tune the YOLOV8 model based on your scenario and place them in `Outputs/Model_wt/`. And replace the name of yolo weight in `definitions.py` as well.

## Dataset preparation

Note: To prepare dataset, one will have to create environment in CARLA simulator and place two cameras. One as traffic view and another as top view (directly above the intersection). Following process can only be done after the data has been collected in the CARLA simualtor.

Organize the paired images with matching filenames as follows:

```text
Dataset/
└── Mcdonald_junc/
    ├── camera_output/
    └── top_view/
```

Set the junction name, YOLO weight path and dataset split ratio in `definitions.py`.

```bash
python Additional_functions.py
```

## Training and evaluation

The proposed AVBT model is implemented in `proposed_model/main_model/` as the `study4model` class.

Before running, enable the `study4model` import in `train_main.py` and set the checkpoint paths and CUDA device in the respective scripts.

```bash
python train_main.py
python test_main.py
```

## Citation

```bibtex
@ARTICLE{prajapati2026avbt,
  author={Prajapati, Rukesh and El-Wakeel, Amr S.},
  journal={IEEE Internet of Things Journal}, 
  title={Sim2Real Dynamic Road Intersection Monitoring via Adaptive Vehicle BEV Transformation Model for the Internet of Vehicles}, 
  year={2026},
  volume={13},
  number={17},
  pages={39683-39701},
  keywords={Modeling;Vehicles;Junctions;Training;Cameras;Internet of Things;Distance measurement;Roads;Simulation;Monitoring;Bird’s-eye view (BEV);deep learning;intelligent transportation systems (ITSs);Internet of Things (IoT);roadside units (RSUs);vehicle pose estimation},
  doi={10.1109/JIOT.2026.3709220}}
```

## Acknowledgment

This work was supported in part by the Defense Advanced Research Projects Agency (DARPA) AI-CRAFT under Grant AWD16069.