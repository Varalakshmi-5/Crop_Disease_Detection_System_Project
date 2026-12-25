import os
from PIL import Image
import shutil

def clean_corrupted_images(dataset_path):
    """
    Scan through dataset and remove corrupted images
    """
    corrupted_count = 0
    total_count = 0
    
    # Create a backup directory for corrupted images
    backup_dir = os.path.join(dataset_path, 'corrupted_backup')
    os.makedirs(backup_dir, exist_ok=True)
    
    # Walk through all directories
    for root, dirs, files in os.walk(dataset_path):
        # Skip the backup directory
        if 'corrupted_backup' in root:
            continue
            
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                total_count += 1
                file_path = os.path.join(root, file)
                
                try:
                    # Try to open and verify the image
                    with Image.open(file_path) as img:
                        img.verify()  # Verify it's a complete image
                        
                    # Try to load it again and convert to RGB
                    with Image.open(file_path) as img:
                        img.convert('RGB')
                        
                except (IOError, OSError, Exception) as e:
                    print(f"Corrupted image found: {file_path} - {str(e)}")
                    corrupted_count += 1
                    
                    # Move corrupted file to backup instead of deleting
                    rel_path = os.path.relpath(root, dataset_path)
                    backup_subdir = os.path.join(backup_dir, rel_path)
                    os.makedirs(backup_subdir, exist_ok=True)
                    
                    backup_path = os.path.join(backup_subdir, file)
                    shutil.move(file_path, backup_path)
                    print(f"Moved to: {backup_path}")
    
    print(f"\nScan complete. Found {corrupted_count} corrupted images out of {total_count} total images.")
    
    if corrupted_count > 0:
        print(f"Corrupted images have been moved to: {backup_dir}")
    else:
        print("No corrupted images found!")

if __name__ == "__main__":
    dataset_path = 'datasets/plantvillage'
    clean_corrupted_images(dataset_path)
    