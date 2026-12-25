import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image, ImageOps
import os
import argparse
import json
import matplotlib.pyplot as plt

class CropDiseasePredictor:
    def __init__(self, model_path, class_names_path):
        self.model = keras.models.load_model(model_path)
        self.class_names = np.load(class_names_path, allow_pickle=True)
        self.img_size = self.model.input_shape[1:3]  # Get input size from model
        
        # Load class indices for mapping
        try:
            with open('class_indices.json', 'r') as f:
                self.class_indices = json.load(f)
        except:
            self.class_indices = {cls: idx for idx, cls in enumerate(self.class_names)}
        
    def preprocess_image(self, image_path):
        # Load and preprocess image
        img = Image.open(image_path).convert('RGB')
        
        # Add padding to maintain aspect ratio
        img = ImageOps.fit(img, self.img_size, Image.LANCZOS, centering=(0.5, 0.5))
        
        img_array = np.array(img) / 255.0  # Normalize to [0, 1]
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        return img_array, img
    
    def predict(self, image_path):
        # Preprocess and predict
        processed_image, original_image = self.preprocess_image(image_path)
        predictions = self.model.predict(processed_image)
        
        # Get top prediction
        predicted_class_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class_idx]
        predicted_class = self.class_names[predicted_class_idx]
        
        # Get top 5 predictions
        top5_idx = np.argsort(predictions[0])[-5:][::-1]
        top5_classes = [self.class_names[i] for i in top5_idx]
        top5_confidences = [predictions[0][i] for i in top5_idx]
        
        return {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'top_predictions': list(zip(top5_classes, top5_confidences)),
            'original_image': original_image
        }
    
    def predict_batch(self, image_dir):
        # Predict for all images in a directory
        results = []
        supported_formats = ('.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP')
        
        for filename in os.listdir(image_dir):
            if filename.lower().endswith(supported_formats):
                image_path = os.path.join(image_dir, filename)
                try:
                    result = self.predict(image_path)
                    result['filename'] = filename
                    results.append(result)
                except Exception as e:
                    print(f"Error processing {filename}: {e}")
        
        return results
        
    def visualize_prediction(self, result, save_path=None):
        """Create a visualization of the prediction results"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Show image
        ax1.imshow(result['original_image'])
        ax1.set_title(f"Predicted: {result['predicted_class']}\nConfidence: {result['confidence']:.2%}")
        ax1.axis('off')
        
        # Show confidence bars
        classes = [cls for cls, conf in result['top_predictions']]
        confidences = [conf for cls, conf in result['top_predictions']]
        
        colors = ['green' if i == 0 else 'blue' for i in range(len(classes))]
        y_pos = np.arange(len(classes))
        
        ax2.barh(y_pos, confidences, align='center', color=colors)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(classes)
        ax2.invert_yaxis()
        ax2.set_xlabel('Confidence')
        ax2.set_title('Top Predictions')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Predict crop disease from image')
    parser.add_argument('--image', type=str, help='Path to input image')
    parser.add_argument('--dir', type=str, help='Path to directory of images')
    parser.add_argument('--model', type=str, default='models/crop_disease_model.h5', 
                        help='Path to trained model')
    parser.add_argument('--classes', type=str, default='models/crop_disease_model_classes.npy', 
                        help='Path to class names file')
    parser.add_argument('--visualize', action='store_true', help='Show visualization of results')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = CropDiseasePredictor(args.model, args.classes)
    
    if args.image:
        # Predict single image
        result = predictor.predict(args.image)
        print(f"Predicted: {result['predicted_class']} (Confidence: {result['confidence']:.2%})")
        print("\nTop predictions:")
        for i, (cls, conf) in enumerate(result['top_predictions'], 1):
            print(f"{i}. {cls} ({conf:.2%})")
            
        if args.visualize:
            predictor.visualize_prediction(result)
            
    elif args.dir:
        # Predict batch of images
        results = predictor.predict_batch(args.dir)
        for result in results:
            print(f"{result['filename']}: {result['predicted_class']} ({result['confidence']:.2%})")
    else:
        print("Please provide either --image or --dir argument")