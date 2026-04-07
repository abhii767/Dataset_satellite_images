"""
Satellite Imagery Dataset Visualizer

Interactive visualization tool for exploring downloaded satellite imagery datasets.
Displays RGB images alongside building, vegetation, and water segmentation masks.

Features:
- Interactive browsing with keyboard controls
- Water pixel distribution analysis
- Dataset statistics and validation
- Support for multiple dataset directories

Author: Anshuman Tomar
Date: 2024
License: MIT
"""

import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import json

# =========================
# Configuration Loading
# =========================
def load_config():
    """Load configuration from config.json file."""
    config_path = 'config.json'
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return json.load(f)
    return None

# =========================
# Directory Selection
# =========================
def select_directory():
    """
    Allow user to select the dataset directory.
    Loads default directories from config.json if available.
    """
    print("Available directories:")
    
    # Load directories from config, or use hardcoded defaults
    config = load_config()
    if config and 'visualize' in config and 'default_directories' in config['visualize']:
        common_dirs = config['visualize']['default_directories']
    else:
        # CONFIGURATION: Default dataset directories (can be customized in config.json)
        common_dirs = [
            r"C:\Users\13ans\OneDrive\Desktop\data",
            r"C:\Users\13ans\OneDrive\Desktop\dataset"
        ]
    
    # Check which directories exist
    existing_dirs = []
    for i, dir_path in enumerate(common_dirs, 1):
        if os.path.exists(dir_path):
            print(f"{i}. {dir_path} [OK]")
            existing_dirs.append(dir_path)
        else:
            print(f"{i}. {dir_path} [X] (not found)")
    
    if not existing_dirs:
        print("\n[ERROR] No valid directories found. Please check config.json or update paths.")
        return None
    
    while True:
        try:
            choice = input(f"\nSelect directory (1-{len(existing_dirs)}): ").strip()

            if choice.isdigit():
                choice_num = int(choice)
                if 1 <= choice_num <= len(existing_dirs):
                    selected_dir = existing_dirs[choice_num - 1]
                    print(f"Selected: {selected_dir}")
                    return selected_dir
                else:
                    print("[X] Invalid choice. Please try again.")
            else:
                print("[X] Please enter a number.")
        except KeyboardInterrupt:
            print("\nExiting...")
            exit(0)
        except Exception as e:
            print(f"[X] Error: {e}. Please try again.")

# =========================
# Dataset Detection
# =========================
def detect_dataset_type(directory):
    """Detect and load dataset files"""
    images_dir = os.path.join(directory, 'images')
    labels_dir = os.path.join(directory, 'labels')
    
    print(f"🔍 Scanning directory: {directory}")
    print(f"  Images dir: {images_dir} {'✓' if os.path.exists(images_dir) else '✗'}")
    print(f"  Labels dir: {labels_dir} {'✓' if os.path.exists(labels_dir) else '✗'}")
    
    if not os.path.exists(images_dir) or not os.path.exists(labels_dir):
        print("❌ Missing required directories")
        return None, None, None, None
    
    # Check for satellite image dataset pattern
    sat_images = glob.glob(os.path.join(images_dir, 'sat_image_*.png'))
    building_masks = glob.glob(os.path.join(labels_dir, 'building_mask_*.png'))
    vegetation_masks = glob.glob(os.path.join(labels_dir, 'vegetation_mask_*.png'))
    
    print(f"🔍 Found files:")
    print(f"  sat_image_*.png: {len(sat_images)} files")
    print(f"  building_mask_*.png: {len(building_masks)} files")
    print(f"  vegetation_mask_*.png: {len(vegetation_masks)} files")
    
    if sat_images and building_masks and vegetation_masks:
        # Match corresponding files by number
        matched_images, matched_building_masks, matched_vegetation_masks = match_files_by_number(
            sat_images, building_masks, vegetation_masks
        )
        if matched_images:
            print(f"✓ Matched {len(matched_images)} complete sets")
            return 'satellite', matched_images, matched_building_masks, matched_vegetation_masks

    print("❌ No complete dataset pattern found")
    return None, None, None, None

def match_files_by_number(images, building_masks, vegetation_masks):
    """Match corresponding files by their number suffix"""
    matched_images = []
    matched_building_masks = []
    matched_vegetation_masks = []
    
    # Create lookup dictionaries
    img_dict = {}
    building_dict = {}
    vegetation_dict = {}
    
    for img_path in images:
        img_num = get_image_number_from_filename(img_path)
        if img_num is not None:
            img_dict[img_num] = img_path
    
    for building_path in building_masks:
        building_num = get_image_number_from_filename(building_path)
        if building_num is not None:
            building_dict[building_num] = building_path
    
    for vegetation_path in vegetation_masks:
        vegetation_num = get_image_number_from_filename(vegetation_path)
        if vegetation_num is not None:
            vegetation_dict[vegetation_num] = vegetation_path
    
    # Find common numbers
    common_numbers = set(img_dict.keys()) & set(building_dict.keys()) & set(vegetation_dict.keys())
    
    if not common_numbers:
        print("❌ No matching file numbers found")
        return [], [], []
    
    # Sort by number and create matched lists
    for num in sorted(common_numbers, key=lambda x: int(x)):
        matched_images.append(img_dict[num])
        matched_building_masks.append(building_dict[num])
        matched_vegetation_masks.append(vegetation_dict[num])
    
    return matched_images, matched_building_masks, matched_vegetation_masks

def get_image_number_from_filename(filename):
    """Extract image number from filename"""
    basename = os.path.basename(filename)
    
    # Handle naming: sat_image_4.png -> 4
    if basename.startswith('sat_image_'):
        num = basename.replace('sat_image_', '').replace('.png', '')
        try:
            # Ensure it's a valid number
            int(num)
            return num
        except ValueError:
            return None
    elif basename.startswith('building_mask_'):
        num = basename.replace('building_mask_', '').replace('.png', '')
        try:
            int(num)
            return num
        except ValueError:
            return None
    elif basename.startswith('vegetation_mask_'):
        num = basename.replace('vegetation_mask_', '').replace('.png', '')
        try:
            int(num)
            return num
        except ValueError:
            return None

    return None

# =========================
# WorldCover Class Definitions
# =========================
def load_worldcover_classes(vegetation_mask_path):
    """Load and colorize WorldCover classes"""
    try:
        print(f"  📁 Loading vegetation mask: {os.path.basename(vegetation_mask_path)}")
        
        # Check if file exists
        if not os.path.exists(vegetation_mask_path):
            raise Exception(f"File does not exist: {vegetation_mask_path}")
        
        # Check file size
        file_size = os.path.getsize(vegetation_mask_path)
        if file_size == 0:
            raise Exception(f"File is empty (0 bytes): {vegetation_mask_path}")
        
        print(f"  📊 File size: {file_size} bytes")
        
        # Try loading with OpenCV
        vegetation_mask = cv2.imread(vegetation_mask_path, cv2.IMREAD_GRAYSCALE)
        if vegetation_mask is None:
            raise Exception(f"OpenCV could not load the image: {vegetation_mask_path}")
        
        print(f"  ✅ Loaded successfully: {vegetation_mask.shape}")
        
        # WorldCover class colors (RGB)
        class_colors = {
            0: [0, 0, 0],        # No data
            10: [255, 255, 100],  # Tree cover
            20: [150, 100, 0],    # Shrubland
            30: [255, 255, 255],  # Grassland
            40: [200, 200, 100],  # Cropland
            50: [255, 100, 100],  # Built-up
            60: [0, 100, 0],      # Barren / sparse vegetation
            70: [100, 200, 255],  # Snow and ice
            80: [0, 0, 255],      # Water bodies
            90: [0, 150, 0],      # Herbaceous vegetation
            95: [0, 100, 100],    # Mangroves
            100: [100, 100, 100]  # Moss and lichen
        }
        
        # Create colored mask
        colored_mask = np.zeros((vegetation_mask.shape[0], vegetation_mask.shape[1], 3), dtype=np.uint8)
        for class_id, color in class_colors.items():
            mask = vegetation_mask == class_id
            colored_mask[mask] = color
        
        # Print unique values found
        unique_values = np.unique(vegetation_mask)
        print(f"  🎨 Unique class values: {unique_values.tolist()}")
        
        return colored_mask, vegetation_mask
        
    except Exception as e:
        print(f"❌ Error loading WorldCover classes: {e}")
        print(f"  File path: {vegetation_mask_path}")
        return None, None

# =========================
# Visualization Functions
# =========================
def visualize_random_images(images_list, building_masks_list, vegetation_masks_list, dataset_type):
    """Visualize 2 random images from the dataset"""
    if len(images_list) < 2:
        print("❌ Need at least 2 images for random visualization")
        return
    
    # Select 2 random images
    import random
    selected_indices = random.sample(range(len(images_list)), 2)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Random Image Visualization - {dataset_type.upper()} Dataset', fontsize=16)
    
    for i, idx in enumerate(selected_indices):
        image_path = images_list[idx]
        building_mask_path = building_masks_list[idx]
        vegetation_mask_path = vegetation_masks_list[idx]
        
        # Load images with error handling
        print(f"  📁 Loading image: {os.path.basename(image_path)}")
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ Could not load image: {image_path}")
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        print(f"  ✅ Image loaded: {image.shape}")
        
        print(f"  📁 Loading building mask: {os.path.basename(building_mask_path)}")
        building_mask = cv2.imread(building_mask_path, cv2.IMREAD_GRAYSCALE)
        if building_mask is None:
            print(f"❌ Could not load building mask: {building_mask_path}")
            continue
        # Resize building mask to match image dimensions
        building_mask = cv2.resize(building_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        print(f"  ✅ Building mask loaded and resized: {building_mask.shape}")

        colored_vegetation, vegetation_mask = load_worldcover_classes(vegetation_mask_path)
        if colored_vegetation is None:
            print(f"❌ Could not load vegetation mask for index {idx}")
            continue
        
        # Resize vegetation masks to match image dimensions
        vegetation_mask = cv2.resize(vegetation_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        colored_vegetation = cv2.resize(colored_vegetation, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        print(f"  ✅ Vegetation masks resized to: {vegetation_mask.shape}")

        # Get image number for title
        img_num = get_image_number_from_filename(image_path)
        title_suffix = f" (Image {img_num})" if img_num else ""
        
        # Original image
        axes[i, 0].imshow(image)
        axes[i, 0].set_title(f'Original Image{title_suffix}')
        axes[i, 0].axis('off')
        
        # Building mask overlay
        building_overlay = image.copy()
        building_overlay[building_mask > 0] = [255, 0, 0]  # Red for buildings
        axes[i, 1].imshow(building_overlay)
        axes[i, 1].set_title(f'Building Overlay{title_suffix}')
        axes[i, 1].axis('off')
        
        # WorldCover classes
        axes[i, 2].imshow(colored_vegetation)
        axes[i, 2].set_title(f'WorldCover Classes{title_suffix}')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    plt.show()

def visualize_single_image_detailed(image_path, building_mask_path, vegetation_mask_path, dataset_type):
    """Create detailed visualization of a single image"""
    print(f"Creating detailed visualization of a single image...")
    
    # Load images with detailed error handling
    print(f"📁 Loading image: {os.path.basename(image_path)}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Could not load image: {image_path}")
        print(f"  File exists: {os.path.exists(image_path)}")
        if os.path.exists(image_path):
            print(f"  File size: {os.path.getsize(image_path)} bytes")
        return
    
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    print(f"✅ Image loaded: {image.shape}")
    
    print(f"📁 Loading building mask: {os.path.basename(building_mask_path)}")
    building_mask = cv2.imread(building_mask_path, cv2.IMREAD_GRAYSCALE)
    if building_mask is None:
        print(f"❌ Could not load building mask: {building_mask_path}")
        print(f"  File exists: {os.path.exists(building_mask_path)}")
        if os.path.exists(building_mask_path):
            print(f"  File size: {os.path.getsize(building_mask_path)} bytes")
        return
    # Resize building mask to match image dimensions
    building_mask = cv2.resize(building_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    print(f"✅ Building mask loaded and resized: {building_mask.shape}")

    colored_vegetation, vegetation_mask = load_worldcover_classes(vegetation_mask_path)
    if colored_vegetation is None:
        print(f"❌ Could not load vegetation mask: {vegetation_mask_path}")
        return
    
    # Resize vegetation masks to match image dimensions
    vegetation_mask = cv2.resize(vegetation_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    colored_vegetation = cv2.resize(colored_vegetation, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    print(f"✅ Vegetation masks resized to: {vegetation_mask.shape}")

    # Get image number for title
    img_num = get_image_number_from_filename(image_path)
    title_suffix = f" (Image {img_num})" if img_num else ""
    
    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Detailed Image Analysis - {dataset_type.upper()} Dataset{title_suffix}', fontsize=16)
    
    # Row 1: Main visualizations
    axes[0, 0].imshow(image)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # Building overlay
    building_overlay = image.copy()
    building_overlay[building_mask > 0] = [255, 0, 0]  # Red for buildings
    axes[0, 1].imshow(building_overlay)
    axes[0, 1].set_title('Building Overlay')
    axes[0, 1].axis('off')
    
    # WorldCover classes
    axes[0, 2].imshow(colored_vegetation)
    axes[0, 2].set_title('WorldCover Classes')
    axes[0, 2].axis('off')
    
    # Row 2: Analysis
    # Building mask
    axes[1, 0].imshow(building_mask, cmap='gray')
    axes[1, 0].set_title('Building Mask')
    axes[1, 0].axis('off')
    
    # Vegetation mask (grayscale)
    axes[1, 1].imshow(vegetation_mask, cmap='viridis')
    axes[1, 1].set_title('Vegetation Mask (Grayscale)')
    axes[1, 1].axis('off')
    
    # Histogram of vegetation classes
    axes[1, 2].hist(vegetation_mask.flatten(), bins=50, alpha=0.7, color='green')
    axes[1, 2].set_title('Vegetation Class Distribution')
    axes[1, 2].set_xlabel('Class ID')
    axes[1, 2].set_ylabel('Pixel Count')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def analyze_water_body_distribution(vegetation_masks_list, dataset_type):
    """Analyze water body distribution across the dataset"""
    print(f"Analyzing water body distribution across {dataset_type} dataset...")
    
    water_counts = []
    total_images = len(vegetation_masks_list)
    
    for i, mask_path in enumerate(vegetation_masks_list):
        try:
            vegetation_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if vegetation_mask is None:
                continue
            
            # Count water pixels (class 80)
            water_pixels = np.sum(vegetation_mask == 80)
            water_counts.append(water_pixels)
            
            if (i + 1) % 100 == 0:
                print(f"  Processed {i + 1}/{total_images} masks...")
                
        except Exception as e:
            print(f"  ⚠ Error processing mask {mask_path}: {e}")
            continue
    
    if not water_counts:
        print("❌ No valid masks found for analysis")
        return
    
    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f'Water Body Distribution Analysis - {dataset_type.upper()} Dataset', fontsize=16)
    
    # Histogram
    ax1.hist(water_counts, bins=50, alpha=0.7, color='blue', edgecolor='black')
    ax1.set_title('Distribution of Water Pixel Counts')
    ax1.set_xlabel('Water Pixels per Image')
    ax1.set_ylabel('Number of Images')
    ax1.grid(True, alpha=0.3)
    
    # Statistics
    water_counts = np.array(water_counts)
    mean_water = np.mean(water_counts)
    median_water = np.median(water_counts)
    std_water = np.std(water_counts)
    
    stats_text = f"""Statistics:
Mean: {mean_water:.1f}
Median: {median_water:.1f}
Std Dev: {std_water:.1f}
Min: {np.min(water_counts)}
Max: {np.max(water_counts)}
Total Images: {len(water_counts)}"""
    
    ax2.text(0.1, 0.9, stats_text, transform=ax2.transAxes, fontsize=12,
              verticalalignment='top', fontfamily='monospace',
              bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    ax2.set_title('Water Pixel Statistics')
    ax2.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"✓ Analysis complete: {len(water_counts)} images processed")
    print(f"  Average water pixels per image: {mean_water:.1f}")

# =========================
# Main Menu
# =========================
def main():
    print("=== Satellite Image Visualization Tool ===")
    
    # Select directory
    target_dir = select_directory()
    
    # Detect dataset type
    dataset_type, images_list, building_masks_list, vegetation_masks_list = detect_dataset_type(target_dir)
    
    if dataset_type is None:
        print("❌ Could not detect dataset type in the selected directory")
        print("Expected structure:")
        print("  - images/ folder containing sat_image_*.png files")
        print("  - labels/ folder containing building_mask_*.png and vegetation_mask_*.png files")

        # Check directory structure
        print("\n🔍 Checking directory structure:")
        images_dir = os.path.join(target_dir, 'images')
        labels_dir = os.path.join(target_dir, 'labels')
        
        if os.path.exists(images_dir):
            print(f"  ✓ Images directory exists: {images_dir}")
            image_files = os.listdir(images_dir)
            print(f"  📁 Found {len(image_files)} files in images directory")
            if image_files:
                print(f"  📋 Sample files: {image_files[:5]}")
        else:
            print(f"  ✗ Images directory missing: {images_dir}")
        
        if os.path.exists(labels_dir):
            print(f"  ✓ Labels directory exists: {labels_dir}")
            label_files = os.listdir(labels_dir)
            print(f"  📁 Found {len(label_files)} files in labels directory")
            if label_files:
                print(f"  📋 Sample files: {label_files[:5]}")
        else:
            print(f"  ✗ Labels directory missing: {labels_dir}")
        
        return
    
    print(f"✓ Dataset detected")
    print(f"  Images: {len(images_list)}")
    print(f"  Building masks: {len(building_masks_list)}")
    print(f"  Vegetation masks: {len(vegetation_masks_list)}")
    
    # Sort lists by image number for consistent ordering
    def sort_by_number(file_list):
        return sorted(file_list, key=lambda x: int(get_image_number_from_filename(x) or 0))
    
    images_list = sort_by_number(images_list)
    building_masks_list = sort_by_number(building_masks_list)
    vegetation_masks_list = sort_by_number(vegetation_masks_list)
    
    while True:
        print(f"\nOptions:")
        print("1. Visualize 2 random images")
        print("2. Analyze water body distribution")
        print("3. Visualize a specific image")
        print("4. Change directory")
        print("5. Debug file loading")
        print("6. Exit")
        
        try:
            choice = input("Enter your choice (1-6): ").strip()

            if choice == '1':
                visualize_random_images(images_list, building_masks_list, vegetation_masks_list, dataset_type)
                
            elif choice == '2':
                analyze_water_body_distribution(vegetation_masks_list, dataset_type)
                
            elif choice == '3':
                # Show available image numbers
                available_numbers = [get_image_number_from_filename(img) for img in images_list]
                available_numbers = [num for num in available_numbers if num is not None]
                print(f"Available image numbers: {', '.join(available_numbers[:20])}{'...' if len(available_numbers) > 20 else ''}")

                img_num = input("Enter image number: ").strip()
                if img_num in available_numbers:
                    # Find the corresponding files
                    for i, img_path in enumerate(images_list):
                        if get_image_number_from_filename(img_path) == img_num:
                            visualize_single_image_detailed(
                                img_path,
                                building_masks_list[i],
                                vegetation_masks_list[i],
                                dataset_type
                            )
                            break
                else:
                    print(f"❌ Image number {img_num} not found")

            elif choice == '4':
                target_dir = select_directory()
                dataset_type, images_list, building_masks_list, vegetation_masks_list = detect_dataset_type(target_dir)
                if dataset_type is None:
                    print("❌ Could not detect dataset type in the new directory")
                    return
                print(f"✓ Switched to new dataset")
                images_list = sort_by_number(images_list)
                building_masks_list = sort_by_number(building_masks_list)
                vegetation_masks_list = sort_by_number(vegetation_masks_list)

            elif choice == '5':
                print("\n🔍 Debug File Loading")
                print(f"Total images: {len(images_list)}")
                print(f"Total building masks: {len(building_masks_list)}")
                print(f"Total vegetation masks: {len(vegetation_masks_list)}")

                if images_list and len(images_list) > 0:
                    print(f"\nTesting first 3 files:")
                    for i in range(min(3, len(images_list))):
                        print(f"\n--- File {i+1} ---")
                        success, msg = test_file_loading(images_list[i], f"Image {i+1}")
                        print(f"  {msg}")

                        if i < len(building_masks_list):
                            success, msg = test_file_loading(building_masks_list[i], f"Building mask {i+1}")
                            print(f"  {msg}")

                        if i < len(vegetation_masks_list):
                            success, msg = test_file_loading(vegetation_masks_list[i], f"Vegetation mask {i+1}")
                            print(f"  {msg}")

            elif choice == '6':
                print("Goodbye!")
                break

            else:
                print("❌ Invalid choice. Please enter 1-6.")

        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
