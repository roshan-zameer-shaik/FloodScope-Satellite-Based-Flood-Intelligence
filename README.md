# 🌊 FloodScope – Satellite-Based Flood Intelligence

**An experimental deep-learning and geospatial application for flood-water segmentation using satellite imagery.**

## 1. Project Overview

FloodScope is a satellite-based flood intelligence prototype developed using Deep Learning and Geospatial AI.

The project uses the IBM–ESA ImpactMesh Flood Dataset and a U-Net image segmentation architecture to classify satellite imagery into three categories:

- No Water
- Permanent Water
- Flood Water

The predicted flood regions are converted into georeferenced GeoTIFF files and visualized through an interactive Streamlit dashboard.

## 2. Problem Statement

Identifying flood-affected regions through manual satellite image analysis can be time-consuming.

FloodScope explores how deep learning and geospatial technologies can help identify potential flood-affected regions from satellite imagery.

## 3. Dataset

**Dataset:** IBM–ESA ImpactMesh Flood Dataset

**Source:** https://huggingface.co/datasets/ibm-esa-geospatial/ImpactMesh-Flood

| Attribute | Details |
|---|---|
| Image type | Sentinel-2 RGB satellite imagery |
| Image dimensions | 256 × 256 pixels |
| Spatial resolution | 10 metres |
| Image channels | 3 (RGB) |
| Total image-mask pairs | 21,619 |
| Training images | 19,448 |
| Validation images | 2,171 |
| Coordinate system | Varies by image |

### Classification Labels

| Class ID | Class Name |
|---|---|
| 0 | No Water |
| 1 | Permanent Water |
| 2 | Flood Water |
| -1 | Ignore / Invalid pixels |

## 4. Technologies Used

- Python
- PyTorch
- U-Net
- Rasterio
- NumPy
- OpenCV
- Matplotlib
- Scikit-learn
- Streamlit

## 5. Project Workflow

<img width="1238" height="2628" alt="image" src="https://github.com/user-attachments/assets/3e4d0a74-eec5-4d86-bc23-3f9185fe12ba" />


## 6. Model Development

A U-Net encoder-decoder architecture was implemented for three-class semantic segmentation.

Three primary trained checkpoints were retained:

| Checkpoint | Training approach |
|---|---|
| `unet_3000_best.pth` | Baseline U-Net |
| `unet_ce_dice_best.pth` | Combined Cross-Entropy and Dice Loss |
| `unet_focal_dice_best.pth` | Combined Focal and Dice Loss |

Additional class-weighting experiments were also conducted during model development.

The Focal + Dice checkpoint was selected for the current experimental flood-map generation workflow.

## 7. Model Evaluation

The selected Focal + Dice checkpoint was evaluated on the complete validation dataset containing 2,171 images.

### Full Validation Results

| Class | IoU | Dice Score | Precision | Recall |
|---|---:|---:|---:|---:|
| No Water | 0.5543 | 0.7133 | 0.8661 | 0.6063 |
| Permanent Water | 0.1029 | 0.1866 | 0.1206 | 0.4120 |
| Flood Water | 0.0788 | 0.1461 | 0.1213 | 0.1836 |

**Mean IoU:** 0.2453

**Mean Dice Score:** 0.3487

### Evaluation Observations

- No Water classification performs better than the two water classes.
- Permanent Water and Flood Water classification remain challenging.
- The model produces false-positive and false-negative predictions.
- Further model improvement and independent validation are required before operational use.

## 8. Geospatial Flood Mapping

The predicted segmentation outputs are exported as GeoTIFF raster files.

Two types of maps are generated:

**Three-Class Prediction Map**

- 0 – No Water
- 1 – Permanent Water
- 2 – Flood Water

**Binary Flood Extent Map**

- 0 – Other classes
- 1 – Predicted Flood Water

The exported maps preserve the source satellite image's coordinate reference system and spatial transform.

The current implementation generates maps for selected validation samples.

## 9. Streamlit Dashboard

The FloodScope dashboard provides:

- Validation image selection.
- Original satellite image visualization.
- Three-class prediction map.
- Binary flood extent map.
- Predicted flood coverage statistics.
- Estimated flood area calculation.
- Pixel distribution visualization.
- GeoTIFF download functionality.

### Running the Dashboard

Activate the Conda environment:

```bash
conda activate floodscope
```

Navigate to the project directory:

```bash
cd /d "C:\Data science teks\Projects\FloodScope"
```

Launch the application:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## 10. Project Folder Structure

```text
FloodScope/
│
├── dataset/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── unet_3000_best.pth
│   ├── unet_ce_dice_best.pth
│   └── unet_focal_dice_best.pth
│
├── modified/
│
├── outputs/
│   ├── predictions/
│   └── flood_maps/
│
├── 01_dataset_exploration.ipynb
├── 02_dataset_eda.ipynb
├── 03_pytorch_dataset_preparation_revised.ipynb
├── 04_unet_training.ipynb
├── 05_model_evaluation.ipynb
├── 06_dataset_quality_audit.ipynb
│
├── app.py
├── README.md
└── requirements.txt
```

## 11. Installation

### Step 1: Clone the repository

```bash
git clone <your-github-repository-url>
cd FloodScope
```

### Step 2: Create a Conda environment

```bash
conda create -n floodscope python=3.11
conda activate floodscope
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Prepare the dataset

Download the IBM–ESA ImpactMesh Flood Dataset and arrange the extracted image and mask files according to the dataset preparation notebook.

### Step 5: Prepare the model and prediction files

Place the selected model checkpoint in the `models/` directory.

Generate the GeoTIFF prediction files using Notebook 05.

### Step 6: Launch the dashboard

```bash
streamlit run app.py
```

## 12. Limitations

FloodScope is an experimental academic prototype.

Current limitations include:

- Weak Flood Water classification performance.
- Confusion between Permanent Water and Flood Water.
- False-positive and false-negative predictions.
- Limited model training experiments using subsets of the available training data.
- No independent operational validation of predicted flood extent.
- No pre-flood and post-flood temporal change detection in the current implementation.

The generated flood maps should not be used for emergency response or operational flood monitoring.

## 13. Future Scope

- Improve minority-class segmentation.
- Explore advanced segmentation architectures.
- Train using more representative satellite imagery.
- Incorporate pre-flood and post-flood satellite imagery.
- Implement temporal flood-change detection.
- Validate results using independent flood observations.
- Extend mapping to larger satellite scenes.
- Add interactive geospatial map visualization.

## 14. Conclusion

FloodScope demonstrates the integration of deep learning, satellite image processing and geospatial technologies for experimental flood-water segmentation.

The project implements a complete workflow covering dataset preparation, model development, model evaluation, geospatial raster generation and interactive visualization.

Although the current model has limitations in flood-class prediction, the project provides a foundation for further research and development in satellite-based flood intelligence.

---

**Project:** FloodScope – Satellite-Based Flood Intelligence  
**Domain:** Disaster Management / Geospatial AI  
**Framework:** PyTorch and Streamlit  
**Dataset:** IBM–ESA ImpactMesh Flood Dataset
