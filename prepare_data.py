import os
import shutil
import random

# --- Configuration ---
SOURCE_DIR = "data/tomato_data"
BASE_DIR = "data/tomato_data_split"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "val")
SPLIT_RATIO = 0.8
# ---

def create_split_folders():
    # Create the base, train, and validation directories
    if os.path.exists(BASE_DIR):
        print(f"Directory '{BASE_DIR}' already exists. Deleting it to ensure a clean split.")
        shutil.rmtree(BASE_DIR)
    
    os.makedirs(TRAIN_DIR)
    os.makedirs(VAL_DIR)
    print(f"Created directories: '{TRAIN_DIR}' and '{VAL_DIR}'")

    # Get class names from the source directory folders
    class_names = [d for d in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, d))]

    for class_name in class_names:
        # Create class subdirectories in both train and val
        os.makedirs(os.path.join(TRAIN_DIR, class_name), exist_ok=True)
        os.makedirs(os.path.join(VAL_DIR, class_name), exist_ok=True)

        # Get all image filenames for the current class
        source_class_dir = os.path.join(SOURCE_DIR, class_name)
        images = os.listdir(source_class_dir)
        random.shuffle(images) # Shuffle the images for a random split

        # Calculate the split point
        split_point = int(len(images) * SPLIT_RATIO)
        train_images = images[:split_point]
        val_images = images[split_point:]

        # Copy files to the train directory
        for image in train_images:
            shutil.copy(os.path.join(source_class_dir, image), os.path.join(TRAIN_DIR, class_name, image))
        
        # Copy files to the validation directory
        for image in val_images:
            shutil.copy(os.path.join(source_class_dir, image), os.path.join(VAL_DIR, class_name, image))

    print("Data splitting complete!")
    print(f"Check the '{BASE_DIR}' folder for the new structure.")


if __name__ == '__main__':
    create_split_folders()