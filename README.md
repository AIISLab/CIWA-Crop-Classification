# CIWA-Crop-Classification

*This repository is built and tested with python 3.12*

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
> 
> \* https://stackoverflow.com/a/4038991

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
