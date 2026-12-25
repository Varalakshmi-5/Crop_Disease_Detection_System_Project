import numpy as np
from tensorflow import keras
from PIL import Image, ImageDraw
import os

def test_model():
    try:
        # Find the latest model
        model_files = [f for f in os.listdir('models') if f.endswith('.h5') and 'crop_disease_model' in f]
        if not model_files:
            print("No model found!")
            return
        
        latest_model = sorted(model_files)[-1]
        model_path = os.path.join('models', latest_model)
        
        # Find classes file
        classes_files = [f for f in os.listdir('models') if f.endswith('.npy') and 'classes' in f]
        classes_path = os.path.join('models', classes_files[0]) if classes_files else 'models/crop_disease_model_classes.npy'
        
        # Load model and classes
        model = keras.models.load_model(model_path)
        class_names = np.load(classes_path, allow_pickle=True)
        
        print(f"✓ Model loaded: {latest_model}")
        print(f"✓ Classes: {list(class_names)}")
        
        # Create a test image
        img = Image.new('RGB', (224, 224), color=(100, 200, 100))  # Green background
        draw = ImageDraw.Draw(img)
        draw.rectangle([50, 50, 150, 150], fill=(200, 100, 100))  # Some pattern
        test_path = 'test_image.jpg'
        img.save(test_path)
        
        # Preprocess and predict
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        predictions = model.predict(img_array)
        predicted_idx = np.argmax(predictions[0])
        confidence = predictions[0][predicted_idx]
        predicted_class = class_names[predicted_idx]
        
        print(f"✓ Prediction: {predicted_class}")
        print(f"✓ Confidence: {confidence:.2%}")
        
        # Clean up
        if os.path.exists(test_path):
            os.remove(test_path)
            
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

if __name__ == "__main__":
    test_model()

