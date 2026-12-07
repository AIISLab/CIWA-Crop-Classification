# CIWA-Crop-Classification

*This repository is built and tested with python 3.12*

## Getting Started

### 1. Clone and enter the project

```bash
git https://github.com/AIISLab/CIWA-Crop-Classification
cd CIWA-Crop-Classification
```

### 2. Create and activate a virtual environment

**Windows (PS):**
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

> If PowerShell refuses to run the activation script, run
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once, then retry. *

**Windows (CMD):**
```bat
py -3.12 -m venv .venv
.venv\Scripts\Activate.bat
```

**Linux/MacOS:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install requirements

*Must be done in this order, as some packages may depend on torch.*

```bash
pip install -r requirements-torch.txt
pip install -r requirements.txt
```

## Dataset Requirements: 
The dataset should be structured as follows. Under the root data directory, there is one folder for each crop class. For each crop, there are subfolders with test, train, and validation splits. Images can be `.jpg`, `.jpeg`, or `.png`.

```
data/  
├── almond  
│   ├── test  
│   ├── train  
│   └── valid  
├── citrus  
│   └── ...
├── fig  
│   └── ...    
├── grape  
│   └── ...  
├── pistachio  
│   └── ...
├── prunuspersica  
│   └── ...  
└── tomato  
    └── ...
```

## Training and Testing models:
Default parameters for training and testing are in `configs/configs.yaml`. Manual overrides can be done on the command line with `parameter=value` after scripts (see examples below). 

Train the model with:
```bash
python train.py model=resnet50 batch_size=32 learning_rate=0.001 weight_decay=0.01
```

Evaluate the model with: 

```bash
python evaluate.py model=resnet50
```
