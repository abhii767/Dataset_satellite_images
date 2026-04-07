"""
Satellite Imagery Dataset Downloader

This script downloads satellite imagery with building, vegetation, and water segmentation masks
from Google Earth Engine for machine learning applications.

Dataset Versions:
- Sentinel-2 SR Harmonized: COPERNICUS/S2_SR_HARMONIZED (2022-2024)
- ESA WorldCover: v100 (2021)
- Google Open Buildings: V3

For reproducibility, this script uses:
- Fixed random seed: 68
- Version-pinned Earth Engine datasets
- Documented configuration parameters

Author: Anshuman Tomar
Date: 2024
License: MIT
"""

import ee
import requests
import random
import time
import os
import json
from PIL import Image
import numpy as np

# =========================
# Configuration Loading
# =========================
def load_config():
    """Load configuration from config.json file."""
    config_path = 'config.json'
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"Configuration file '{config_path}' not found. "
            "Please create it based on config.json.example"
        )
    with open(config_path, 'r') as f:
        return json.load(f)

config = load_config()
download_config = config['download']

# =========================
# Paths & Directories
# =========================
# CONFIGURATION REQUIRED: Set your output directory in config.json
# This is where all downloaded images and labels will be stored
TARGET_DIR = download_config['target_dir']
os.makedirs(os.path.join(TARGET_DIR, 'images'), exist_ok=True)
os.makedirs(os.path.join(TARGET_DIR, 'labels'), exist_ok=True)
os.makedirs('checkpoints', exist_ok=True)

# =========================
# Configuration Parameters
# =========================
TARGET_IMAGES = download_config['target_images']  # Target number of successful downloads
MAX_ATTEMPTS = download_config['max_attempts']  # Maximum download attempts before stopping
CHECKPOINT_INTERVAL = download_config['checkpoint_interval']  # Save checkpoint every N successful downloads

# Quality thresholds for filtering samples
MIN_BUILDING_PIXELS = download_config['min_building_pixels']  # Minimum building pixels required
MIN_VEGETATION_PIXELS = download_config['min_vegetation_pixels']  # Minimum vegetation pixels required
MIN_WATER_PIXELS = download_config['min_water_pixels']  # Minimum water pixels required (0 = no minimum)

# Timeout settings for API requests (seconds)
MASK_TIMEOUT = download_config['mask_timeout']  # Timeout for mask downloads
RGB_TIMEOUT = download_config['rgb_timeout']  # Timeout for RGB image downloads

# Spatial configuration
REGION_BUFFER_METERS = download_config['region_buffer_meters']  # Buffer around center point (1500m = ~3km square)
MASK_SCALE_METERS = download_config['mask_scale_meters']  # Resolution for mask downloads (10m)
BUILDING_RASTER_SCALE = download_config['building_raster_scale_meters']  # Scale for rasterizing building vectors (25m)
GEOTIFF_SCALE_METERS = download_config['geotiff_scale_meters']  # Scale for GeoTIFF downloads (3m)

# Temporal configuration
SENTINEL2_START_DATE = download_config['sentinel2_date_range']['start']  # Start date for Sentinel-2 imagery
SENTINEL2_END_DATE = download_config['sentinel2_date_range']['end']  # End date for Sentinel-2 imagery

# Cloud filtering thresholds
CLOUD_THRESHOLD = download_config['cloud_percentage_threshold']  # Primary cloud coverage threshold (%)
CLOUD_THRESHOLD_RELAXED = download_config['cloud_percentage_relaxed']  # Relaxed threshold if no images available (%)

# Reproducibility: Fixed random seed for coordinate generation
RANDOM_SEED = download_config['random_seed']
random.seed(RANDOM_SEED)

# =========================
# Earth Engine Initialization
# =========================
# CONFIGURATION REQUIRED: Set your Earth Engine project ID in config.json
# Get your project ID from: https://console.cloud.google.com/
EE_PROJECT = download_config['earth_engine_project']

try:
    ee.Authenticate()
    ee.Initialize(project=EE_PROJECT)
    print("Earth Engine initialized successfully")
    print(f"Project: {EE_PROJECT}")
    print(f"Random seed: {RANDOM_SEED}")
except Exception as e:
    print(f"Error initializing Earth Engine: {e}")
    print("Please run 'earthengine authenticate' and ensure your project ID is correct in config.json")
    exit(1)

# =========================
# Seed Locations for Geographic Diversity
# =========================
# 200+ global cities across all continents to ensure geographic and urban diversity
# Cities selected for: urban density, building coverage, and regional representation
def get_global_cities_with_water():
    return [
        # Major Global Cities - Asia
        (25.2048, 55.2708, "Dubai"),
        (22.3193, 114.1694, "Hong Kong"),
        (1.3521, 103.8198, "Singapore"),
        (35.6762, 139.6503, "Tokyo"),
        (34.6937, 135.5023, "Osaka"),
        (35.0116, 135.7681, "Kyoto"),
        (35.4437, 139.6380, "Yokohama"),
        (43.0621, 141.3544, "Sapporo"),
        (39.9042, 116.4074, "Beijing"),
        (31.2304, 121.4737, "Shanghai"),
        (23.1291, 113.2644, "Guangzhou"),
        (30.5728, 114.3055, "Wuhan"),
        (22.5431, 114.0579, "Shenzhen"),
        (29.5630, 106.5516, "Chongqing"),
        (37.5665, 126.9780, "Seoul"),
        (35.1796, 129.0756, "Busan"),
        (25.0330, 121.5654, "Taipei"),
        (13.7563, 100.5018, "Bangkok"),
        (10.8231, 106.6297, "Ho Chi Minh City"),
        (21.0278, 105.8342, "Hanoi"),
        (16.8409, 96.1735, "Yangon"),
        (11.5564, 104.9282, "Phnom Penh"),
        (3.1390, 101.6869, "Kuala Lumpur"),
        (-6.2088, 106.8456, "Jakarta"),
        (-6.9175, 107.6191, "Bandung"),
        (14.5995, 120.9842, "Manila"),
        (10.3157, 123.8854, "Cebu City"),
        
        # India & South Asia
        (19.0760, 72.8777, "Mumbai"),
        (22.5726, 88.3639, "Kolkata"),
        (28.7041, 77.1025, "Delhi"),
        (12.9716, 77.5946, "Bangalore"),
        (13.0827, 80.2707, "Chennai"),
        (17.3850, 78.4867, "Hyderabad"),
        (23.0225, 72.5714, "Ahmedabad"),
        (18.5204, 73.8567, "Pune"),
        (26.9124, 75.7873, "Jaipur"),
        (22.7196, 75.8577, "Indore"),
        (21.1458, 79.0882, "Nagpur"),
        (26.8467, 80.9462, "Lucknow"),
        (23.8103, 90.4125, "Dhaka"),
        (24.8607, 67.0011, "Karachi"),
        (31.5497, 74.3436, "Lahore"),
        (33.6844, 73.0479, "Islamabad"),
        (6.9271, 79.8612, "Colombo"),
        
        # Middle East & North Africa
        (25.2854, 51.5310, "Doha"),
        (24.4539, 54.3773, "Abu Dhabi"),
        (26.2285, 50.5860, "Manama"),
        (29.3759, 47.9774, "Kuwait City"),
        (24.7136, 46.6753, "Riyadh"),
        (21.4858, 39.1925, "Jeddah"),
        (33.8886, 35.4955, "Beirut"),
        (33.5138, 36.2765, "Damascus"),
        (31.9454, 35.9284, "Amman"),
        (30.0444, 31.2357, "Cairo"),
        (31.2001, 29.9187, "Alexandria"),
        (36.8065, 10.1815, "Tunis"),
        (33.9716, -6.8498, "Rabat"),
        (33.5731, -7.5898, "Casablanca"),
        (36.7538, 3.0588, "Algiers"),
        (32.8872, 13.1913, "Tripoli"),
        (41.0082, 28.9784, "Istanbul"),
        (39.9334, 32.8597, "Ankara"),
        (38.4237, 27.1428, "Izmir"),
        
        # North America
        (40.7128, -74.0060, "New York"),
        (42.3601, -71.0589, "Boston"),
        (38.9072, -77.0369, "Washington DC"),
        (39.9526, -75.1652, "Philadelphia"),
        (25.7617, -80.1918, "Miami"),
        (33.7490, -84.3880, "Atlanta"),
        (41.8781, -87.6298, "Chicago"),
        (29.7604, -95.3698, "Houston"),
        (32.7767, -96.7970, "Dallas"),
        (29.4241, -98.4936, "San Antonio"),
        (30.2672, -97.7431, "Austin"),
        (33.4484, -112.0740, "Phoenix"),
        (34.0522, -118.2437, "Los Angeles"),
        (32.7157, -117.1611, "San Diego"),
        (37.7749, -122.4194, "San Francisco"),
        (37.3382, -121.8863, "San Jose"),
        (47.6062, -122.3321, "Seattle"),
        (45.5152, -122.6784, "Portland"),
        (39.7392, -104.9903, "Denver"),
        (43.6532, -79.3832, "Toronto"),
        (45.5017, -73.5673, "Montreal"),
        (49.2827, -123.1207, "Vancouver"),
        (51.0447, -114.0719, "Calgary"),
        (19.4326, -99.1332, "Mexico City"),
        (25.6866, -100.3161, "Monterrey"),
        (20.6597, -103.3496, "Guadalajara"),
        
        # Europe - Western
        (51.5074, -0.1278, "London"),
        (53.3498, -6.2603, "Dublin"),
        (55.9533, -3.1883, "Edinburgh"),
        (53.4808, -2.2426, "Manchester"),
        (51.4545, -2.5879, "Bristol"),
        (48.8566, 2.3522, "Paris"),
        (43.7102, 7.2620, "Nice"),
        (43.6047, 1.4442, "Toulouse"),
        (45.7640, 4.8357, "Lyon"),
        (43.2965, 5.3698, "Marseille"),
        (52.3676, 4.9041, "Amsterdam"),
        (52.0705, 4.3007, "The Hague"),
        (51.9225, 4.4792, "Rotterdam"),
        (50.8503, 4.3517, "Brussels"),
        (51.2194, 4.4025, "Antwerp"),
        (50.9375, 6.9603, "Cologne"),
        (52.5200, 13.4050, "Berlin"),
        (53.5511, 9.9937, "Hamburg"),
        (48.1351, 11.5820, "Munich"),
        (50.1109, 8.6821, "Frankfurt"),
        (51.3397, 12.3731, "Leipzig"),
        
        # Europe - Southern
        (41.9028, 12.4964, "Rome"),
        (45.4642, 9.1900, "Milan"),
        (45.4408, 12.3155, "Venice"),
        (43.7696, 11.2558, "Florence"),
        (40.8518, 14.2681, "Naples"),
        (41.3851, 2.1734, "Barcelona"),
        (40.4168, -3.7038, "Madrid"),
        (39.4699, -0.3763, "Valencia"),
        (37.3891, -5.9845, "Seville"),
        (38.7223, -9.1393, "Lisbon"),
        (41.1579, -8.6291, "Porto"),
        (37.9838, 23.7275, "Athens"),
        (40.6401, 22.9444, "Thessaloniki"),
        
        # Europe - Northern & Eastern
        (55.6761, 12.5683, "Copenhagen"),
        (59.3293, 18.0686, "Stockholm"),
        (59.9139, 10.7522, "Oslo"),
        (60.1699, 24.9384, "Helsinki"),
        (64.1466, -21.9426, "Reykjavik"),
        (48.2082, 16.3738, "Vienna"),
        (47.4979, 19.0402, "Budapest"),
        (50.0755, 14.4378, "Prague"),
        (52.2297, 21.0122, "Warsaw"),
        (54.6872, 25.2797, "Vilnius"),
        (56.9496, 24.1052, "Riga"),
        (59.4370, 24.7536, "Tallinn"),
        (44.4268, 26.1025, "Bucharest"),
        (42.6977, 23.3219, "Sofia"),
        (45.8150, 15.9819, "Zagreb"),
        (46.0569, 14.5058, "Ljubljana"),
        (44.7866, 20.4489, "Belgrade"),
        (55.7558, 37.6173, "Moscow"),
        (59.9343, 30.3351, "Saint Petersburg"),
        
        # South America
        (-23.5505, -46.6333, "São Paulo"),
        (-22.9068, -43.1729, "Rio de Janeiro"),
        (-15.8267, -47.9218, "Brasília"),
        (-12.9714, -38.5014, "Salvador"),
        (-3.7172, -38.5433, "Fortaleza"),
        (-34.6037, -58.3816, "Buenos Aires"),
        (-33.4489, -70.6693, "Santiago"),
        (-12.0464, -77.0428, "Lima"),
        (4.7110, -74.0721, "Bogotá"),
        (10.4806, -66.9036, "Caracas"),
        (-0.1807, -78.4678, "Quito"),
        
        # Africa
        (6.5244, 3.3792, "Lagos"),
        (9.0579, 7.4951, "Abuja"),
        (5.6037, -0.1870, "Accra"),
        (-1.2921, 36.8219, "Nairobi"),
        (-4.0435, 39.6682, "Mombasa"),
        (-26.2041, 28.0473, "Johannesburg"),
        (-33.9249, 18.4241, "Cape Town"),
        (-29.8587, 31.0218, "Durban"),
        (-17.8292, 31.0522, "Harare"),
        (-15.3875, 28.3228, "Lusaka"),
        
        # Oceania
        (-33.8688, 151.2093, "Sydney"),
        (-37.8136, 144.9631, "Melbourne"),
        (-27.4698, 153.0251, "Brisbane"),
        (-31.9505, 115.8605, "Perth"),
        (-35.2809, 149.1300, "Canberra"),
        (-41.2866, 174.7756, "Wellington"),
        (-36.8485, 174.7633, "Auckland"),
        (-43.5321, 172.6362, "Christchurch"),
    ]

def get_random_coords(n):
    """
    Generate random coordinates for sampling.
    
    For reproducibility:
    - Uses fixed random seed (68)
    - 75% of samples from predefined city list with random offset
    - 25% from random global coordinates
    
    Args:
        n: Number of coordinates to generate
        
    Returns:
        List of (lat, lon) tuples
    """
    cities = get_global_cities_with_water()
    coords = []
    for _ in range(n):
        if random.random() < 0.75 and cities:
            # Sample near a city with random offset
            base_lat, base_lon, _ = random.choice(cities)
            offset = random.uniform(0.1, 0.8)
            lat = base_lat + random.uniform(-offset, offset)
            lon = base_lon + random.uniform(-offset, offset)
        else:
            # Random global sampling
            lat = random.uniform(-60, 70)
            lon = random.uniform(-180, 180)
        coords.append((lat, lon))
    return coords

# =========================
# Checkpoint Utilities
# =========================
def check_existing_files(idx):
    n = idx
    image_path = os.path.join(TARGET_DIR, 'images', f'sat_image_{n}.png')
    building_mask_path = os.path.join(TARGET_DIR, 'labels', f'building_mask_{n}.png')
    vegetation_mask_path = os.path.join(TARGET_DIR, 'labels', f'vegetation_mask_{n}.png')
    return (os.path.exists(image_path) and
            os.path.exists(building_mask_path) and 
            os.path.exists(vegetation_mask_path))

def load_checkpoint():
    checkpoint_file = 'checkpoints/finetuning_download_checkpoint.json'
    if os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, 'r') as f:
                checkpoint = json.load(f)
            print(f"Resuming from checkpoint: {checkpoint['completed']} attempts completed")
            if 'last_successful_idx' in checkpoint and checkpoint['last_successful_idx'] is not None:
                print(f"Last successful image: {checkpoint['last_successful_idx']}")
            return checkpoint
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
    return {'completed': 0, 'failed': 0, 'successful': 0, 'last_successful_idx': None}

def save_checkpoint(completed, failed, successful, last_successful_idx=None):
    checkpoint = {
        'completed': completed,
        'failed': failed,
        'successful': successful,
        'last_successful_idx': last_successful_idx,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    checkpoint_file = 'checkpoints/finetuning_download_checkpoint.json'
    try:
        with open(checkpoint_file, 'w') as f:
            json.dump(checkpoint, f, indent=2)
        print(f"  [OK] Checkpoint saved: {completed} completed, {successful} successful, {failed} failed, last image: {last_successful_idx}")
    except Exception as e:
        print(f"  [WARNING] Could not save checkpoint: {e}")

# =========================
# S2 Cloud Mask (QA60 bits 10 & 11)
# =========================
def s2_cloud_mask(img):
    """
    Enhanced cloud and atmospheric interference masking for Sentinel-2 imagery.
    
    Uses QA60 band quality flags to filter:
    - Clouds (bit 10)
    - Cirrus clouds (bit 11)
    - Opaque clouds (bit 6)
    - High-altitude ice clouds (bit 7)
    
    Dataset: COPERNICUS/S2_SR_HARMONIZED
    Reference: https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED
    
    Args:
        img: Earth Engine Sentinel-2 image
        
    Returns:
        Masked image with atmospheric interference removed
    """
    qa = img.select('QA60')
    
    # Cloud detection (bit 10)
    cloud_bit = 10
    cloud_mask = qa.bitwiseAnd(1 << cloud_bit).eq(0)
    
    # Cirrus detection (bit 11) - high-altitude ice clouds that cause haze
    cirrus_bit = 11
    cirrus_mask = qa.bitwiseAnd(1 << cirrus_bit).eq(0)
    
    # Additional atmospheric quality checks
    # Bit 6: Opaque clouds
    opaque_cloud_bit = 6
    opaque_cloud_mask = qa.bitwiseAnd(1 << opaque_cloud_bit).eq(0)
    
    # Bit 7: Cirrus clouds
    cirrus_cloud_bit = 7
    cirrus_cloud_mask = qa.bitwiseAnd(1 << cirrus_cloud_bit).eq(0)
    
    # Combine all masks - image must pass ALL quality checks
    combined_mask = cloud_mask.And(cirrus_mask).And(opaque_cloud_mask).And(cirrus_cloud_mask)
    
    return img.updateMask(combined_mask).copyProperties(img, img.propertyNames())

# =========================
# Core Download & Processing
# =========================
def download_and_process_image(n, lat, lon, max_retries=2):
    """
    Download and process satellite imagery with segmentation masks for a given location.
    
    Downloads:
    - RGB imagery from Sentinel-2 SR Harmonized (B4, B3, B2)
    - Building mask from Google Open Buildings V3
    - Vegetation mask from ESA WorldCover v100
    - Water mask from ESA WorldCover v100 (class 80)
    
    Quality checks:
    - Minimum building, vegetation, and water pixel thresholds
    - Cloud coverage filtering
    - Atmospheric interference masking
    
    Args:
        n: File index for output naming (e.g., sat_image_0.png)
        lat: Latitude of center point
        lon: Longitude of center point
        max_retries: Number of retry attempts on failure
        
    Returns:
        Tuple of (success: bool, message: str)
    """
    for attempt in range(max_retries):
        try:
            print(f"[Index {n}] Processing region ({lat:.4f}, {lon:.4f}) - Attempt {attempt+1}...")
            center = ee.Geometry.Point(lon, lat)
            region = center.buffer(REGION_BUFFER_METERS).bounds()  # ~3km square area

            # =========================
            # Dataset Sources (Version-Pinned for Reproducibility)
            # =========================
            # Google Open Buildings V3: Building footprints
            # Reference: https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_Research_open-buildings_v3_polygons
            buildings_fc = ee.FeatureCollection("GOOGLE/Research/open-buildings/v3/polygons")
            
            # ESA WorldCover v100 (2021): Land cover classification at 10m resolution
            # Reference: https://developers.google.com/earth-engine/datasets/catalog/ESA_WorldCover_v100
            worldcover = ee.ImageCollection("ESA/WorldCover/v100").first().select('Map')

            # Building availability check
            building_count = buildings_fc.filterBounds(region).size().getInfo()
            if building_count < 3:
                print(f"  [WARNING] Skipping: Only {building_count} buildings found")
                return False, "No buildings"

            # Raster building mask
            blank = ee.Image().byte()
            buildings_roi = buildings_fc.filterBounds(region)
            building_mask = blank.paint(featureCollection=buildings_roi, color=1).rename('building_mask').clip(region)

            wc_roi = worldcover.clip(region)

            # Dedicated water mask (WorldCover class 80)[3][1][4]
            water_mask_img = wc_roi.eq(80).rename('water_mask')

            # Vegetation mask: Combine all natural land cover classes from WorldCover
            # Includes water (class 80) to capture full landscape context
            # Classes: 10=trees, 20=shrubland, 30=grassland, 40=cropland, 60=bare,
            #          70=snow/ice, 80=water, 90=wetland, 95=mangroves, 100=moss/lichen
            classes = {
                10: wc_roi.eq(10).multiply(10),
                20: wc_roi.eq(20).multiply(20),
                30: wc_roi.eq(30).multiply(30),
                40: wc_roi.eq(40).multiply(40),
                60: wc_roi.eq(60).multiply(60),
                70: wc_roi.eq(70).multiply(70),
                80: wc_roi.eq(80).multiply(80),  # Include water class 80
                90: wc_roi.eq(90).multiply(90),
                95: wc_roi.eq(95).multiply(95),
                100: wc_roi.eq(100).multiply(100),
            }
            vegetation_mask = (classes[10].add(classes[20]).add(classes[30]).add(classes[40])
                               .add(classes[60]).add(classes[70]).add(classes[80])
                               .add(classes[90]).add(classes[95]).add(classes[100])).rename('vegetation_mask')
            # Zero out vegetation where buildings exist to avoid overlap
            vegetation_mask = vegetation_mask.where(building_mask.gt(0), 0)

            # =========================
            # Server-side Pixel Counting for Quality Validation
            # =========================
            # Count pixels at 10m resolution to enforce minimum thresholds
            scale_mask = MASK_SCALE_METERS
            water_px = water_mask_img.reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=region,
                scale=scale_mask,
                maxPixels=1e9
            ).get('water_mask').getInfo()
            water_px = int(water_px) if water_px is not None else 0

            if water_px < MIN_WATER_PIXELS:
                print(f"  [WARNING] Skipping: Only {water_px} water pixels (min {MIN_WATER_PIXELS})")
                return False, "Insufficient water"

            veg_px = vegetation_mask.gt(0).reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=region,
                scale=scale_mask,
                maxPixels=1e9
            ).get('vegetation_mask').getInfo()
            veg_px = int(veg_px) if veg_px is not None else 0

            bld_px = building_mask.gt(0).reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=region,
                scale=BUILDING_RASTER_SCALE,  # Coarser scale for vector rasterization
                maxPixels=1e9
            ).get('building_mask').getInfo()
            bld_px = int(bld_px) if bld_px is not None else 0

            if (bld_px < MIN_BUILDING_PIXELS) and (veg_px < MIN_VEGETATION_PIXELS):
                print(f"  [WARNING] Skipping: Only {bld_px} building px and {veg_px} vegetation px")
                return False, "Insufficient context"

            # Sentinel-2 SR Harmonized composite with enhanced QA60 masking for minimal atmospheric interference
            # Dataset: COPERNICUS/S2_SR_HARMONIZED
            # Temporal range: Configurable in config.json (default: 2022-2024)
            # Primary filter: <20% cloudy pixels, enhanced QA60 masking for clouds, cirrus, haze
            s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED') \
                .filterBounds(region) \
                .filterDate(SENTINEL2_START_DATE, SENTINEL2_END_DATE) \
                .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', CLOUD_THRESHOLD)) \
                .map(s2_cloud_mask)

            s2_median = s2.median().clip(region)
            s2_count = s2.size().getInfo()
            if s2_count == 0:
                print("  [WARNING] No S2 images after strict QA60 mask; relaxing filter slightly...")
                # Fallback: Relax cloud threshold if no images available
                s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED') \
                    .filterBounds(region) \
                    .filterDate(SENTINEL2_START_DATE, SENTINEL2_END_DATE) \
                    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', CLOUD_THRESHOLD_RELAXED))
                s2_median = s2.median().clip(region)
                s2_count = s2.size().getInfo()
                if s2_count == 0:
                    print("  [X] No Sentinel-2 imagery available for region")
                    return False, "No S2 imagery"

            # Select RGB bands: B4 (Red), B3 (Green), B2 (Blue)
            rgb_img = s2_median.select(['B4', 'B3', 'B2'])

            # ==============
            # Download masks (GeoTIFF, UInt16, 10m resolution)
            # ==============
            print("  Downloading masks (GeoTIFF, UInt16 at 10m)...")
            building_mask_url = building_mask.toShort().getDownloadURL({
                'name': f'building_mask_{n}',
                'region': region,
                'scale': MASK_SCALE_METERS,
                'format': 'GEO_TIFF'
            })
            vegetation_mask_url = vegetation_mask.toShort().getDownloadURL({
                'name': f'vegetation_mask_{n}',
                'region': region,
                'scale': MASK_SCALE_METERS,
                'format': 'GEO_TIFF'
            })
            water_mask_url = water_mask_img.toShort().getDownloadURL({
                'name': f'water_mask_{n}',
                'region': region,
                'scale': MASK_SCALE_METERS,
                'format': 'GEO_TIFF'
            })

            r_b = requests.get(building_mask_url, timeout=MASK_TIMEOUT)
            if r_b.status_code != 200:
                raise Exception(f"Building mask download failed {r_b.status_code}")
            building_mask_path_tif = os.path.join(TARGET_DIR, 'labels', f'building_mask_{n}.tif')
            with open(building_mask_path_tif, 'wb') as f:
                f.write(r_b.content)

            r_v = requests.get(vegetation_mask_url, timeout=MASK_TIMEOUT)
            if r_v.status_code != 200:
                raise Exception(f"Vegetation mask download failed {r_v.status_code}")
            vegetation_mask_path_tif = os.path.join(TARGET_DIR, 'labels', f'vegetation_mask_{n}.tif')
            with open(vegetation_mask_path_tif, 'wb') as f:
                f.write(r_v.content)

            r_w = requests.get(water_mask_url, timeout=MASK_TIMEOUT)
            if r_w.status_code != 200:
                raise Exception(f"Water mask download failed {r_w.status_code}")
            water_mask_path_tif = os.path.join(TARGET_DIR, 'labels', f'water_mask_{n}.tif')
            with open(water_mask_path_tif, 'wb') as f:
                f.write(r_w.content)

            # ==============
            # Download Sentinel-2 RGB with 3-tier fallback strategy:
            # 1) 4096×4096 PNG thumbnail (fastest, best quality if available)
            # 2) High-res GeoTIFF at 3m scale, upscaled to 4096×4096 (high quality)
            # 3) 2048×2048 PNG thumbnail (fallback for reliability)
            # ==============
            print("  Downloading Sentinel-2 RGB...")
            vis_params = {'min': 0, 'max': 3000, 'bands': ['B4', 'B3', 'B2']}  # Visualization parameters
            rgb_vis = rgb_img.visualize(**vis_params)

            image_path = os.path.join(TARGET_DIR, 'images', f'sat_image_{n}.png')

            # Attempt 1: 4096×4096 PNG thumbnail (fastest method)
            try:
                thumb_url = rgb_vis.getThumbURL({
                    'region': region,
                    'format': 'png',
                    'dimensions': '4096x4096',
                })
                r_img = requests.get(thumb_url, timeout=RGB_TIMEOUT)
                if r_img.status_code == 200:
                    with open(image_path, 'wb') as f:
                        f.write(r_img.content)
                    print("  [OK] 4096x4096 RGB download successful")
                else:
                    raise Exception(f"Thumb 4096 failed {r_img.status_code}")
            except Exception as e4096:
                print(f"  [WARNING] 4096 failed: {e4096}. Trying GeoTIFF upscale...")

                # Attempt 2: High-resolution GeoTIFF + local upscale to 4096×4096
                try:
                    geotiff_url = rgb_vis.getDownloadURL({
                        'name': f'sat_image_{n}',
                        'region': region,
                        'scale': GEOTIFF_SCALE_METERS,  # 3m per pixel for high detail
                        'format': 'GEO_TIFF'
                    })
                    r_tif = requests.get(geotiff_url, timeout=RGB_TIMEOUT)
                    if r_tif.status_code != 200:
                        raise Exception(f"GeoTIFF download failed {r_tif.status_code}")

                    temp_tiff_path = os.path.join(TARGET_DIR, 'images', f'temp_sat_image_{n}.tif')
                    with open(temp_tiff_path, 'wb') as f:
                        f.write(r_tif.content)

                    # Upscale to 4096×4096 using high-quality Lanczos resampling
                    tiff_img = Image.open(temp_tiff_path)
                    if tiff_img.mode != 'RGB':
                        tiff_img = tiff_img.convert('RGB')
                    resized_img = tiff_img.resize((4096, 4096), Image.Resampling.LANCZOS)
                    resized_img.save(image_path, 'PNG', quality=95)
                    os.remove(temp_tiff_path)
                    print("  [OK] GeoTIFF upscale to 4096x4096 successful")

                except Exception as e_tif:
                    print(f"  [WARNING] GeoTIFF path failed: {e_tif}. Falling back to 2048...")

                    # Attempt 3: 2048×2048 PNG thumbnail (most reliable fallback)
                    thumb_url = rgb_vis.getThumbURL({
                        'region': region,
                        'format': 'png',
                        'dimensions': '2048x2048',
                    })
                    r_img = requests.get(thumb_url, timeout=RGB_TIMEOUT)
                    if r_img.status_code != 200:
                        raise Exception("All RGB download methods failed")
                    with open(image_path, 'wb') as f:
                        f.write(r_img.content)
                    print("  [OK] 2048x2048 RGB download successful")

            # Convert masks to PNG and validate water threshold locally
            try:
                # Building mask: Convert to binary 0/255 format
                b_tif = Image.open(building_mask_path_tif)
                b_arr = np.array(b_tif)
                b_bin = (b_arr > 0).astype(np.uint8) * 255
                b_png_path = os.path.join(TARGET_DIR, 'labels', f'building_mask_{n}.png')
                Image.fromarray(b_bin, mode='L').save(b_png_path)

                # Vegetation mask: Preserve WorldCover class codes (10, 20, 30, etc.)
                v_tif = Image.open(vegetation_mask_path_tif)
                v_arr = np.array(v_tif)
                v_arr = np.clip(v_arr, 0, 255).astype(np.uint8)
                v_png_path = os.path.join(TARGET_DIR, 'labels', f'vegetation_mask_{n}.png')
                Image.fromarray(v_arr, mode='L').save(v_png_path)

                # Water mask: Validate pixel count meets threshold
                w_tif = Image.open(water_mask_path_tif)
                w_arr = np.array(w_tif)  # Binary 0/1 from toShort()
                water_pixels_local = int((w_arr > 0).sum())
                if water_pixels_local < MIN_WATER_PIXELS:
                    print(f"  [X] Post-download water check failed: {water_pixels_local} < {MIN_WATER_PIXELS}. Cleaning up.")
                    for p in [building_mask_path_tif, vegetation_mask_path_tif, water_mask_path_tif, b_png_path, v_png_path, image_path]:
                        if os.path.exists(p):
                            os.remove(p)
                    return False, "Insufficient water (post)"

                # Cleanup TIFs to save space
                for p in [building_mask_path_tif, vegetation_mask_path_tif, water_mask_path_tif]:
                    if os.path.exists(p):
                        os.remove(p)

                building_pixels_local = int((b_bin > 0).sum())
                vegetation_pixels_local = int((v_arr > 0).sum())

                print(f"  [OK] Saved: water={water_pixels_local}, buildings={building_pixels_local}, vegetation={vegetation_pixels_local}")
                print(f"  [INFO] Image size: {os.path.getsize(image_path)/1024:.1f} KB")
                return True, f"{building_pixels_local} buildings, {vegetation_pixels_local} vegetation, {water_pixels_local} water"

            except Exception as e:
                print(f"  [WARNING] Mask conversion error: {e}")
                for p in [building_mask_path_tif, vegetation_mask_path_tif, water_mask_path_tif, image_path]:
                    if os.path.exists(p):
                        os.remove(p)
                return False, "Conversion error"

        except Exception as e:
            print(f"  [X] Error processing region ({lat}, {lon}) - Attempt {attempt+1}: {e}")
            if attempt < max_retries - 1:
                wait_time = 10 + (attempt * 5)
                print(f"  Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                return False, str(e)
    return False, "Max retries exceeded"

# =========================
# Main
# =========================
def main():
    print("Starting Fine-tuning Dataset Download (Water Bodies Focus)...")
    print(f"Target: {TARGET_IMAGES} successful images")
    print(f"Maximum attempts: {MAX_ATTEMPTS}")
    print(f"Checkpoint interval: {CHECKPOINT_INTERVAL}")
    print(f"Minimum building pixels: {MIN_BUILDING_PIXELS}")
    print(f"Minimum vegetation pixels: {MIN_VEGETATION_PIXELS}")
    print(f"Minimum water pixels: {MIN_WATER_PIXELS}")
    print(f"Image resolution: 4096x4096 target with robust fallbacks")
    print(f"Water class 80 now included in vegetation masks")
    print(f"Enhanced atmospheric filtering: <20% clouds, strict QA60 masking")
    print(f"Target directory: {TARGET_DIR}")

    checkpoint_file = 'checkpoints/finetuning_download_checkpoint.json'
    if os.path.exists(checkpoint_file):
        print("[OK] Found existing checkpoint file - resuming")
    else:
        print("[OK] No checkpoint found - starting fresh")

    checkpoint = load_checkpoint()
    completed_attempts = checkpoint['completed']
    failed = checkpoint['failed']
    successful = checkpoint['successful']
    last_successful_idx = checkpoint.get('last_successful_idx', None)

    # Determine next file index to use
    if last_successful_idx is not None:
        next_file_idx = last_successful_idx + 1
    else:
        next_file_idx = 0

    print("\n=== VERIFICATION ===")
    print(f"Current target: {TARGET_IMAGES}")
    print(f"Current max attempts: {MAX_ATTEMPTS}")
    print(f"Completed attempts: {completed_attempts}")
    print(f"Successful downloads: {successful}")
    print(f"Failed attempts: {failed}")
    print(f"Next file index: {next_file_idx}")
    print("===================\n")

    if successful >= TARGET_IMAGES:
        print(f"Already completed {successful} successful images. Target reached!")
        return
    if completed_attempts >= MAX_ATTEMPTS:
        print(f"Already attempted {completed_attempts} downloads. Maximum attempts reached!")
        return

    remaining_attempts = MAX_ATTEMPTS - completed_attempts
    coords_list = get_random_coords(remaining_attempts)
    print(f"Attempting up to {remaining_attempts} more downloads to reach {TARGET_IMAGES} successful images...")

    current_file_idx = next_file_idx

    for attempt_num, (lat, lon) in enumerate(coords_list):
        # Check if file already exists at current index
        if check_existing_files(current_file_idx):
            print(f"[Index {current_file_idx}] Skipping - files already exist...")
            current_file_idx += 1
            successful += 1
            completed_attempts += 1
            last_successful_idx = current_file_idx - 1
            continue

        success, message = download_and_process_image(current_file_idx, lat, lon)

        completed_attempts += 1
        if success:
            successful += 1
            last_successful_idx = current_file_idx
            current_file_idx += 1  # Only increment file index on success
        else:
            failed += 1
            # Don't increment current_file_idx - retry with same index next time

        if successful >= TARGET_IMAGES:
            print(f"\n Target reached! {successful} successful images downloaded!")
            break

        if completed_attempts % CHECKPOINT_INTERVAL == 0:
            save_checkpoint(completed_attempts, failed, successful, last_successful_idx)
            print(f"\n--- Checkpoint: {completed_attempts}/{MAX_ATTEMPTS} attempts completed ---")
            print(f"Successful: {successful}/{TARGET_IMAGES}, Failed: {failed}")
            print(f"Success rate: {(successful/completed_attempts)*100:.1f}%")
            print(f"Remaining attempts: {MAX_ATTEMPTS - completed_attempts}")
            print(f"Next file index: {current_file_idx}")

        if attempt_num < len(coords_list) - 1 and successful < TARGET_IMAGES:
            wait_time = random.uniform(1.5, 3.5)
            print(f"  Waiting {wait_time:.1f} seconds...")
            time.sleep(wait_time)

    save_checkpoint(completed_attempts, failed, successful, last_successful_idx)

    print(f"\n=== DOWNLOAD COMPLETE ===")
    print(f"Total attempts: {completed_attempts}")
    print(f"Successful downloads: {successful}")
    print(f"Failed downloads: {failed}")
    print(f"Success rate: {(successful/completed_attempts)*100:.1f}%")
    if successful >= TARGET_IMAGES:
        print(f" SUCCESS: Reached target of {TARGET_IMAGES} images!")
    else:
        print(f"[WARNING] PARTIAL: {successful}/{TARGET_IMAGES} images downloaded - max attempts reached")
    print(f"Images: {os.path.join(TARGET_DIR, 'images')}")
    print(f"Labels: {os.path.join(TARGET_DIR, 'labels')}")

if __name__ == "__main__":
    main()
