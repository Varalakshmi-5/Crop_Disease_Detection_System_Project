import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import datetime
import json
from custom_data_loader import SafeImageDataGenerator

class CropDiseaseTrainer:
    def __init__(self, data_path, img_size=(224, 224), batch_size=32):
        self.data_path = data_path
        self.img_size = img_size
        self.batch_size = batch_size
        self.model = None
        self.history = None
        self.class_names = []
        
    def create_data_generators(self):
        # Get class names (excluding corrupted_backup)
        self.class_names = sorted([d for d in os.listdir(self.data_path) 
                                 if os.path.isdir(os.path.join(self.data_path, d)) and d != 'corrupted_backup'])
        self.n_classes = len(self.class_names)
        
        print(f"Found {self.n_classes} classes: {self.class_names}")
        
        # Create data generators
        self.train_generator = SafeImageDataGenerator(
            directory=self.data_path,
            batch_size=self.batch_size,
            dim=self.img_size,
            n_classes=self.n_classes,
            shuffle=True
        )
        
        # For validation, we'll use a smaller subset
        self.val_generator = SafeImageDataGenerator(
            directory=self.data_path,
            batch_size=self.batch_size,
            dim=self.img_size,
            n_classes=self.n_classes,
            shuffle=False
        )
        
        # Save class indices for later use
        self.class_indices = {cls: idx for idx, cls in enumerate(self.class_names)}
        with open('class_indices.json', 'w') as f:
            json.dump(self.class_indices, f, indent=4)
        
    def build_model(self):
        # Using transfer learning with EfficientNetB0
        base_model = EfficientNetB0(
            include_top=False,
            weights=None,
            input_shape=(self.img_size[0], self.img_size[1], 3)
        )
        
        # Freeze the base model initially
        base_model.trainable = False
        
        # Add custom head
        inputs = keras.Input(shape=(self.img_size[0], self.img_size[1], 3))
        x = base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.2)(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(self.n_classes, activation='softmax')(x)
        
        self.model = keras.Model(inputs, outputs)
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(self.model.summary())
        
    def train(self, epochs=30):
        # Callbacks
        early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-7)
        
        # Create models directory if it doesn't exist
        if not os.path.exists('models'):
            os.makedirs('models')
        
        # Train the model
        self.history = self.model.fit(
            self.train_generator,
            epochs=epochs,
            validation_data=self.val_generator,
            callbacks=[early_stop, reduce_lr],
            verbose=1
        )
        
    def save_model(self, model_name='crop_disease_model'):
        # Save the model with timestamp
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = f'models/{model_name}_{timestamp}.h5'
        self.model.save(model_path)
        print(f"Model saved to {model_path}")
        
        # Save class names
        np.save(f'models/{model_name}_classes.npy', self.class_names)
        
    def plot_training_history(self):
        if not self.history:
            print("No training history available.")
            return
            
        # Plot training history
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.history.history['accuracy'], label='Training Accuracy')
        plt.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(self.history.history['loss'], label='Training Loss')
        plt.plot(self.history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

if __name__ == "__main__":
    # First, remove the corrupted_backup folder if it exists
    backup_path = 'datasets/plantvillage/corrupted_backup'
    if os.path.exists(backup_path):
        import shutil
        shutil.rmtree(backup_path)
        print("Removed corrupted_backup folder")
    
    # Initialize trainer
    trainer = CropDiseaseTrainer(
        data_path='datasets/plantvillage',
        img_size=(224, 224),
        batch_size=16  # Smaller batch size to avoid memory issues
    )
    
    # Prepare data
    trainer.create_data_generators()
    
    # Build and train model
    trainer.build_model()
    trainer.train(epochs=20)  # Start with fewer epochs
    
    # Save and plot results
    trainer.save_model()
    trainer.plot_training_history()
    
    print("Training completed successfully!")