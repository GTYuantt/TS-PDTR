# Revisiting Challenges in Real-world Video Colonoscopy using End-to-End Two Stream Polyp Detection Transformer (TS-PDTR)

This repository implements **TS-PDTR** (Two Stream Polyp Detection Transformer), a state-of-the-art DETR-like polyp detector for colonoscopy videos. The model combines RGB and optical flow information using transformer-based architecture to achieve superior polyp detection performance during real-world colonoscopy.

(The full version of clean code implemented in mmdetection framework is coming soon.)

<img src="figs/overview.png" alt="Overview of the TS-PDTR" width="600"/>




## 🛠️ Installation

1. **Clone the repository**
```bash
git clone https://github.com/GTYuantt/TS-PDTR
cd TS-PDTR
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Prepare your environment**
```bash
# Ensure CUDA is available for GPU acceleration
python -c "import torch; print(torch.cuda.is_available())"
```

## 📊 Dataset Preparation

### Data Format
The system expects data in COCO-style format with the following structure:

```
dataset/
├── annotations/
│   ├── train.json
│   └── val.json
├── train/
│   ├── rgb/
│   │   ├── dataset_video_00001.jpg
│   │   ├── dataset_video_00002.jpg
│   │   └── ...
│   └── flow/
│       ├── dataset_video_00001.flo
│       ├── dataset_video_00002.flo
│       └── ...
└── val/
    ├── rgb/
    └── flow/
```

### Optical Flow Generation
Use the PWC-Net.

## 🏃‍♂️ Training

### Training with ResNet50 backbone (4 scale)
```bash
bash scripts/train_enhanced.sh
```

### Training with Swin-L backbone (5 scale)
```bash
bash scripts/train_swin.sh
```


## 🙏 Acknowledgments

- DINO from IDEA-Research for the detection transformer architecture foundation.
