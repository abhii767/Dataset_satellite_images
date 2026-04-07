# Dataset Information

## Dataset Versions and Sources

This document provides detailed version information for all datasets used in the satellite imagery download pipeline, ensuring reproducibility for research purposes.

### Sentinel-2 SR Harmonized

- **Dataset ID**: `COPERNICUS/S2_SR_HARMONIZED`
- **Provider**: European Space Agency (ESA) / Copernicus Programme
- **Version**: Harmonized (atmospherically corrected)
- **Temporal Coverage**: 2022-01-01 to 2024-12-31 (configurable)
- **Spatial Resolution**: 10m (bands B2, B3, B4)
- **Bands Used**: 
  - B4 (Red): 665 nm
  - B3 (Green): 560 nm
  - B2 (Blue): 490 nm
- **Processing Level**: Level-2A (Bottom of Atmosphere reflectance)
- **Reference**: https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED
- **Citation**: 
  ```
  Copernicus Sentinel data [Year]. Processed by ESA.
  ```

### ESA WorldCover

- **Dataset ID**: `ESA/WorldCover/v100`
- **Provider**: European Space Agency (ESA)
- **Version**: v100 (2021)
- **Temporal Coverage**: 2021 (single year snapshot)
- **Spatial Resolution**: 10m
- **Band Used**: `Map` (land cover classification)
- **Classes**:
  - 10: Tree cover
  - 20: Shrubland
  - 30: Grassland
  - 40: Cropland
  - 50: Built-up
  - 60: Bare / sparse vegetation
  - 70: Snow and ice
  - 80: Permanent water bodies
  - 90: Herbaceous wetland
  - 95: Mangroves
  - 100: Moss and lichen
- **Reference**: https://developers.google.com/earth-engine/datasets/catalog/ESA_WorldCover_v100
- **Citation**:
  ```
  Zanaga, D., Van De Kerchove, R., De Keersmaecker, W., Souverijns, N., Brockmann, C., 
  Quast, R., Wevers, J., Grosu, A., Paccini, A., Vergnaud, S., Cartus, O., Santoro, M., 
  Fritz, S., Georgieva, I., Lesiv, M., Carter, S., Herold, M., Li, Linlin, Tsendbazar, N.E., 
  Ramoino, F., Arino, O., 2021. ESA WorldCover 10 m 2020 v100. 
  https://doi.org/10.5281/zenodo.5571936
  ```

### Google Open Buildings

- **Dataset ID**: `GOOGLE/Research/open-buildings/v3/polygons`
- **Provider**: Google Research
- **Version**: V3
- **Temporal Coverage**: Various (building footprints from multiple sources and years)
- **Spatial Resolution**: Vector polygons (variable precision)
- **Geometry Type**: Polygon
- **Coverage**: Global (with regional variations in completeness)
- **Attributes**:
  - `area_in_meters`: Building area in square meters
  - `confidence`: Confidence score (0-1)
  - `full_plus_code`: Plus code location identifier
- **Reference**: https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_Research_open-buildings_v3_polygons
- **Citation**:
  ```
  W. Sirko, S. Kashubin, M. Ritter, A. Annkah, Y.S.E. Bouchareb, Y. Dauphin, D. Keysers, 
  M. Neumann, M. Cisse, J.A. Quinn. Continental-scale building detection from high 
  resolution satellite imagery. arXiv:2107.12283, 2021.
  ```

## Reproducibility Parameters

### Random Seed
- **Value**: 68
- **Purpose**: Ensures reproducible coordinate generation
- **Applied to**: 
  - City selection from seed list
  - Random offset generation around cities
  - Random global coordinate sampling

### Geographic Sampling Strategy
- **City-based sampling**: 75% of samples
  - 200+ predefined global cities
  - Random offset: 0.1 to 0.8 degrees from city center
- **Random global sampling**: 25% of samples
  - Latitude range: -60° to 70° (excludes polar regions)
  - Longitude range: -180° to 180° (global coverage)

### Quality Thresholds
- **Cloud coverage**: <20% (primary), <30% (fallback)
- **Minimum building pixels**: 500 (at 25m rasterization scale)
- **Minimum vegetation pixels**: 300 (at 10m scale)
- **Minimum water pixels**: 0 (no minimum, allows diverse samples)

### Spatial Configuration
- **Region size**: ~3km × 3km (1500m buffer around center point)
- **Mask resolution**: 10m per pixel
- **RGB image target**: 4096×4096 pixels
- **RGB fallback**: 2048×2048 pixels
- **GeoTIFF scale**: 3m per pixel (for high-resolution fallback)

### Temporal Configuration
- **Sentinel-2 date range**: 2022-01-01 to 2024-12-31
- **Composite method**: Median (reduces cloud artifacts and temporal variations)

## Data Format Specifications

### RGB Images
- **Format**: PNG
- **Bit depth**: 8-bit per channel
- **Channels**: 3 (RGB)
- **Dimensions**: 4096×4096 or 2048×2048 pixels
- **Value range**: 0-255 (scaled from 0-3000 reflectance values)
- **Naming**: `sat_image_{index}.png`

### Building Masks
- **Format**: PNG (grayscale)
- **Bit depth**: 8-bit
- **Values**: 0 (no building), 255 (building)
- **Dimensions**: Variable (10m resolution, ~300×300 pixels for 3km region)
- **Naming**: `building_mask_{index}.png`

### Vegetation Masks
- **Format**: PNG (grayscale)
- **Bit depth**: 8-bit
- **Values**: WorldCover class codes (10, 20, 30, 40, 60, 70, 80, 90, 95, 100)
- **Dimensions**: Variable (10m resolution, ~300×300 pixels for 3km region)
- **Naming**: `vegetation_mask_{index}.png`
- **Note**: Includes water class (80) for complete landscape context

### Water Masks
- **Format**: PNG (grayscale)
- **Bit depth**: 8-bit
- **Values**: 0 (no water), 255 (water)
- **Dimensions**: Variable (10m resolution, ~300×300 pixels for 3km region)
- **Naming**: `water_mask_{index}.png`

## Quality Control Measures

### Atmospheric Filtering
- **QA60 band masking**: Filters clouds, cirrus, and atmospheric interference
- **Bit flags used**:
  - Bit 10: Cloud detection
  - Bit 11: Cirrus detection
  - Bit 6: Opaque clouds
  - Bit 7: Cirrus clouds
- **Method**: All quality checks must pass (AND operation)

### Download Reliability
- **Retry attempts**: 2 per location
- **Timeout settings**:
  - Mask downloads: 300 seconds
  - RGB downloads: 600 seconds
- **Fallback strategy**: 3-tier approach for RGB imagery
- **Checkpoint system**: Progress saved every 20 successful downloads

### Validation Checks
- **Server-side**: Pixel counting before download
- **Client-side**: Post-download verification
- **Cleanup**: Failed downloads are removed to prevent partial data

## Known Limitations

### Geographic Coverage
- **Building data**: Open Buildings V3 coverage varies by region
  - High coverage: North America, Europe, parts of Asia
  - Limited coverage: Some African and South American regions
- **Sentinel-2 coverage**: Global, but temporal availability varies
  - Frequent revisit: Mid-latitudes
  - Less frequent: Polar regions, persistent cloud cover areas

### Temporal Considerations
- **Sentinel-2 data**: 2022-2024 (may not reflect current conditions)
- **WorldCover**: 2021 snapshot (land cover may have changed)
- **Open Buildings**: Various dates (building footprints from different years)

### Quality Variations
- **Cloud coverage**: Some regions have persistent clouds, reducing sample quality
- **Seasonal effects**: Snow, ice, and vegetation vary by season
- **Urban development**: Rapid urban growth may not be captured in older datasets

## Version Control

### Script Version
- **Version**: 1.0.0
- **Date**: 2024
- **Python**: 3.8+
- **Dependencies**: See requirements.txt

### Dataset Snapshot Date
- **Download date**: [To be filled when dataset is generated]
- **Earth Engine API version**: [To be filled]
- **Total samples**: [To be filled]
- **Success rate**: [To be filled]

## Updates and Maintenance

To update dataset versions:
1. Modify `config.json` with new date ranges or parameters
2. Update this document with new version information
3. Document changes in CHANGELOG.md (if created)
4. Re-run download script with updated configuration

## Contact

For questions about dataset versions or reproducibility:
- Open an issue on GitHub
- Contact: 13.anshuman@gmail.com
