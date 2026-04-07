# Diabetic-Retinopathy-Detection


## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Team-Rookie/diabetic-retinopathy-detection.git
cd diabetic-retinopathy-detection
```


### 2. Create and Activate a Virtual Environment

```bash
python -m venv venv
./venv/Scripts/activate # On Mac: source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download Pre-trained Models

- Download from the drive links ([Pre Trained Model Download Links](#pre-trained-model-download-links)) or train using scripts in `deep-learning-model/train/*`.
- Place all `.pth` files into `./app/model/` (directory already exists) with these exact names:
  - `cnn_v1_best.pth`
  - `cnn_v2_best.pth`
  - `cnn_v3_best.pth`
  - `resnet50_best.pth`
  - `efficientnet_b0_best.pth`
  - `efficientnet_b4_best.pth`

### 5. Start Backend (FastAPI)

```bash
python app.py --debug   # remove --debug for quiet mode (no logs)
```

Server runs at http://localhost:8000 by default.

### 5. Start Frontend

> Yet to be implemented

#### Pre Trained Model Download Links

| Model Name                         | Download Link                                   |
|------------------------------------|-------------------------------------------------|
| Model Version-1                    | [Link](https://drive.google.com/file/d/1cqYuTE3t-wvPa_yiUGruhGFCD7U2Z8UQ/view?usp=drive_link) |
| Model Version-2                    | [Link](https://drive.google.com/file/d/1uZPH7TzdHvOZkbg8v0loDPhAj6KfJEbx/view?usp=drive_link) |
| Model Version-3                    | [Link](https://drive.google.com/file/d/1LJ3m82TmTAL31UihXtSsM1TLfowQ2h-B/view?usp=drive_link) |
| ResNet Model                       | [Link](https://drive.google.com/file/d/1TovWcxnTwsADOE_OaOEPnAiCbp1NNbar/view?usp=drive_link) |
| EfficientNetB0 Model               | [Link](https://drive.google.com/file/d/1lUEWLrTnAx9uWKd-_rqHmeRLNbp1PfGl/view?usp=drive_link) |
| EfficientNetB4 Model (Best Model)  | [Link](https://drive.google.com/file/d/1o4cI7eWnfhqeG8ZxvPlOYWwAZTrsypUW/view?usp=drive_link) |
| All Models Folder                  | [Folder Link](https://drive.google.com/drive/folders/1T5Uy3NrYzIXfALfjPsK3HPSzLwHSqqr6?usp=drive_link) |
