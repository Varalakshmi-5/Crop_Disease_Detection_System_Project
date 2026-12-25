import os
import numpy as np
from PIL import Image, ImageFile
import tensorflow as tf
from tensorflow import keras

# Allow loading of truncated images
ImageFile.LOAD_TRUNCATED_IMAGES = True

class SafeImageDataGenerator(keras.utils.Sequence):
    def __init__(self, directory, batch_size=32, dim=(224, 224), n_channels=3, n_classes=14, shuffle=True):
        self.directory = directory
        self.batch_size = batch_size
        self.dim = dim
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.shuffle = shuffle
        self.classes = sorted(os.listdir(directory))
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        self.image_paths = []
        self.labels = []
        
        # Load all valid image paths
        for class_name in self.classes:
            if class_name == 'corrupted_backup':
                continue  # Skip backup directory
                
            class_dir = os.path.join(directory, class_name)
            if not os.path.isdir(class_dir):
                continue
                
            for filename in os.listdir(class_dir):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    self.image_paths.append(os.path.join(class_dir, filename))
                    self.labels.append(self.class_to_idx[class_name])
        
        self.indices = np.arange(len(self.image_paths))
        if self.shuffle:
            np.random.shuffle(self.indices)
    
    def __len__(self):
        return int(np.floor(len(self.image_paths) / self.batch_size))
    
    def __getitem__(self, index):
        indices = self.indices[index*self.batch_size:(index+1)*self.batch_size]
        batch_x = []
        batch_y = []
        
        for i in indices:
            try:
                # Load and preprocess image
                img = Image.open(self.image_paths[i])
                img = img.convert('RGB')
                img = img.resize(self.dim)
                img_array = np.array(img) / 255.0
                
                batch_x.append(img_array)
                batch_y.append(self.labels[i])
            except Exception as e:
                # Skip corrupted images
                print(f"Skipping corrupted image: {self.image_paths[i]} - {e}")
                continue
        
        if not batch_x:  # If all images in batch are corrupted
            return self.__getitem__((index + 1) % self.__len__())
        
        # Convert to one-hot encoding
        batch_y = keras.utils.to_categorical(batch_y, num_classes=self.n_classes)
        
        return np.array(batch_x), np.array(batch_y)
    
    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)