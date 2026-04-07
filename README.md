# Satellite Imagery Dataset Downloader

A reproducible dataset generation pipeline for downloading satellite imagery with building, vegetation, and water segmentation masks using Google Earth Engine.

## Overview

This repository provides scripts to download and visualize satellite imagery datasets for machine learning applications, particularly focused on water body detection and urban scene understanding. The pipeline uses Sentinel-2 imagery and multiple Earth Engine datasets to create high-quality training data.

## Features

- **Multi-source data integration**: Combines Sentinel-2 SR Harmonized imagery, ESA WorldCover v100, and Google Open Buildings V3
- **High-resolution outputs**: 4096×4096 RGB images with corresponding segmentation masks
- **Global coverage**: 200+ seed cities across all continents for geographic diversity
- **Robust downloading**: Multi-tier fallback strategy for reliable data acquisition
- **Checkpoint system**: Resume interrupted downloads without data loss
- **Quality filtering**: Atmospheric interference detection, cloud masking, and pixel threshold validation

## Dataset Versions

| Dataset | Version | Purpose | Resolution |
|---------|---------|---------|------------|
| Sentinel-2 SR Harmonized | COPERNICUS/S2_SR_HARMONIZED | RGB imagery | 10m (B2, B3, B4) |
| ESA WorldCover | v100 (2021) | Land cover classification | 10m |
| Google Open Buildings | V3 | Building footprints | Vector |

## Requirements

### System Requirements
- Python 3.8+
- Internet connection for Earth Engine API
- Sufficient disk space (approximately 50-100 GB for 25,000 images)

### Python Dependencies

```bash
pip install earthengine-api requests pillow numpy
```

Create a `requirements.txt`:
```
earthengine-api>=0.1.384
requests>=2.31.0
Pillow>=10.0.0
numpy>=1.24.0
matplotlib>=3.7.0
```

### Earth Engine Setup

1. **Create a Google Earth Engine account**: https://earthengine.google.com/signup/
2. **Create a Cloud Project**: https://console.cloud.google.com/
3. **Authenticate Earth Engine**:
   ```bash
   earthengine authenticate
   ```
4. **Update configuration**: Edit `config.json` and set your `earth_engine_project` ID

## Configuration

Edit `config.json` to customize download parameters:

```json
{
  "download": {
    "target_dir": "/path/to/output/directory",
    "earth_engine_project": "your-project-id",
    "target_images": 25000,
    "max_attempts": 20000,
    "random_seed": 68
  }
}
```

### Key Parameters

- **target_dir**: Output directory for images and labels
- **earth_engine_project**: Your Google Earth Engine project ID
- **target_images**: Number of successful images to download
- **max_attempts**: Maximum download attempts before stopping
- **random_seed**: Fixed seed (68) for reproducibility
- **min_building_pixels**: Minimum building pixels required (500)
- **min_vegetation_pixels**: Minimum vegetation pixels required (300)
- **min_water_pixels**: Minimum water pixels required (0 for diverse samples)

## Usage

### Download Dataset

```bash
python download.py
```

The script will:
1. Initialize Earth Engine with your project
2. Load or create checkpoint file
3. Generate random coordinates from 200+ global cities
4. Download RGB imagery and segmentation masks
5. Validate quality thresholds
6. Save checkpoints every 20 successful downloads

### Output Structure

```
data/
├── images/
│   ├── sat_image_0.png
│   ├── sat_image_1.png
│   └── ...
└── labels/
    ├── building_mask_0.png
    ├── vegetation_mask_0.png
    ├── water_mask_0.png
    ├── building_mask_1.png
    └── ...
```

### Visualize Dataset

```bash
python visualize.py
```

Interactive visualization tool to:
- Browse downloaded images and masks
- Analyze water pixel distributions
- Verify data quality
- Navigate through dataset with keyboard controls

## Data Specifications

### RGB Images
- **Format**: PNG
- **Target Resolution**: 4096×4096 pixels
- **Fallback Resolutions**: 2048×2048 if 4096 unavailable
- **Bands**: Sentinel-2 B4 (Red), B3 (Green), B2 (Blue)
- **Value Range**: 0-3000 (scaled to 0-255 for visualization)
- **Coverage**: ~3km × 3km ground area

### Segmentation Masks

#### Building Mask
- **Format**: PNG (grayscale)
- **Values**: 0 (no building), 255 (building)
- **Source**: Google Open Buildings V3
- **Resolution**: 10m per pixel

#### Vegetation Mask
- **Format**: PNG (grayscale)
- **Values**: WorldCover class codes (10, 20, 30, 40, 60, 70, 80, 90, 95, 100)
- **Source**: ESA WorldCover v100
- **Resolution**: 10m per pixel
- **Classes**:
  - 10: Tree cover
  - 20: Shrubland
  - 30: Grassland
  - 40: Cropland
  - 60: Bare/sparse vegetation
  - 70: Snow and ice
  - 80: Permanent water bodies
  - 90: Herbaceous wetland
  - 95: Mangroves
  - 100: Moss and lichen

#### Water Mask
- **Format**: PNG (grayscale)
- **Values**: 0 (no water), 255 (water)
- **Source**: ESA WorldCover v100 (class 80)
- **Resolution**: 10m per pixel

## Quality Control

### Atmospheric Filtering
- Cloud coverage < 20% (relaxed to 30% if no images available)
- QA60 band masking for clouds and cirrus
- Opaque cloud detection
- Atmospheric interference filtering

### Pixel Thresholds
- Minimum 500 building pixels (ensures urban context)
- Minimum 300 vegetation pixels (ensures landscape diversity)
- Minimum 0 water pixels (allows diverse samples including dry regions)

### Download Fallback Strategy
1. **Primary**: 4096×4096 PNG thumbnail
2. **Secondary**: High-resolution GeoTIFF (3m scale) upscaled to 4096×4096
3. **Tertiary**: 2048×2048 PNG thumbnail

## Checkpoint System

The script automatically saves progress to `checkpoints/finetuning_download_checkpoint.json`:

```json
{
  "completed": 1000,
  "failed": 150,
  "successful": 850,
  "last_successful_idx": 849,
  "timestamp": "2024-01-15 14:30:00"
}
```

To resume an interrupted download, simply run `python download.py` again.

## Reproducibility

### Random Seed
The script uses a fixed random seed (68) for reproducible coordinate generation:
```python
random.seed(68)
```

### Geographic Distribution
- 75% of samples from 200+ predefined global cities
- 25% from random global coordinates (-60° to 70° latitude)
- City offsets: 0.1 to 0.8 degrees from city center

### Dataset Versions
All Earth Engine datasets are version-pinned:
- Sentinel-2: `COPERNICUS/S2_SR_HARMONIZED`
- WorldCover: `ESA/WorldCover/v100`
- Open Buildings: `GOOGLE/Research/open-buildings/v3/polygons`

## Limitations

- **API Quotas**: Google Earth Engine has usage limits; large downloads may require multiple sessions
- **Geographic Bias**: Seed cities favor populated regions; random sampling provides global coverage
- **Temporal Coverage**: Sentinel-2 data from 2022-01-01 to 2024-12-31
- **Cloud Coverage**: Some regions may have persistent cloud cover, reducing available samples
- **Building Data**: Open Buildings V3 coverage varies by region

## Troubleshooting

### Authentication Errors
```bash
earthengine authenticate --force
```

### Timeout Errors
Increase timeout values in `config.json`:
```json
"mask_timeout": 600,
"rgb_timeout": 1200
```

### Insufficient Samples
- Reduce `min_building_pixels`, `min_vegetation_pixels`, or `min_water_pixels`
- Increase `cloud_percentage_threshold`
- Increase `max_attempts`

## Citation

If you use this dataset generation pipeline in your research, please cite:

```bibtex
@software{satellite_dataset_downloader,
  title={Satellite Imagery Dataset Downloader},
  author={Anshuman Tomar},
  year={2024},
  url={https://github.com/abhii767/Dataset_satellite_images}
}
```

## License

MIT License - See LICENSE file for details

## Acknowledgments

- Google Earth Engine for providing satellite imagery and geospatial datasets
- European Space Agency for WorldCover land cover data
- Google Research for Open Buildings dataset
- Copernicus Programme for Sentinel-2 imagery

## Contact

For questions or issues, please open a GitHub issue or contact 13.anshuman@gmail.com
