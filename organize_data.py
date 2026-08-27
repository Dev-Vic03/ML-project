import os
import shutil
from pathlib import Path

# Path where your patient folders (8863, 16896, etc.) are located
source_dir = Path('data/cancer_images') 
target_dir = Path('data/organized_cancer_images')

# Create unified class folders
(target_dir / '0').mkdir(parents=True, exist_ok=True)
(target_dir / '1').mkdir(parents=True, exist_ok=True)

print("Organizing dataset by class (0 and 1)...")

# Loop through all patient folders and extract images into class folders
for class_label in ['0', '1']:
    # Search for all images inside nested '0' or '1' subfolders
    for img_path in source_dir.rglob(f'*/{class_label}/*.png'):
        # Generate a unique filename using parent folder names to avoid overwrites
        new_filename = f"{img_path.parent.parent.name}_{img_path.name}"
        destination = target_dir / class_label / new_filename
        
        # Copy image to target directory
        shutil.copy(img_path, destination)

print("Dataset organized successfully!")
print(f"Class 0 images: {len(list((target_dir / '0').glob('*')))}")
print(f"Class 1 images: {len(list((target_dir / '1').glob('*')))}")