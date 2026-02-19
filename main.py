import os
from flask import Flask, render_template, request, send_from_directory, url_for

# Initialize Flask app
app = Flask(__name__)

print("🚀 Initializing Brain Tumor Detection System...")
print(f"📁 Current directory: {os.getcwd()}")

# ========== SAFE MODEL LOADING ==========
model = None
model_loaded = False

try:
    from tensorflow.keras.models import load_model
    from keras.preprocessing.image import load_img, img_to_array
    import numpy as np
    
    MODEL_PATH = 'models/model.h5'
    
    # Check if model file exists
    if os.path.exists(MODEL_PATH):
        print(f"✅ Found model at: {MODEL_PATH}")
        model = load_model(MODEL_PATH)
        model_loaded = True
        print("✅ Model loaded successfully!")
    else:
        print(f"❌ Model not found at: {MODEL_PATH}")
        print("⚠ Running in demo mode with mock predictions")
        
except ImportError as e:
    print(f"⚠ TensorFlow/Keras not available: {e}")
    print("⚠ Running in demo mode")
except Exception as e:
    print(f"⚠ Error loading model: {e}")
    print("⚠ Running in demo mode")
# ========================================

# Class labels (for both real and demo mode)
class_labels = ['pituitary', 'glioma', 'notumor', 'meningioma']

# Define the uploads folder
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
    print(f"✅ Created uploads folder: {UPLOAD_FOLDER}")

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Helper function to predict tumor type
def predict_tumor(image_path):
    if model_loaded and model is not None:
        # REAL PREDICTION with model
        IMAGE_SIZE = 128
        img = load_img(image_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
        img_array = img_to_array(img) / 255.0  # Normalize pixel values
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

        predictions = model.predict(img_array)
        predicted_class_index = np.argmax(predictions, axis=1)[0]
        confidence_score = np.max(predictions, axis=1)[0]

        if class_labels[predicted_class_index] == 'notumor':
            return "✅ No Tumor Detected", confidence_score
        else:
            tumor_type = class_labels[predicted_class_index].capitalize()
            return f"⚠ Tumor Detected: {tumor_type}", confidence_score
    else:
        # DEMO MODE - Mock predictions
        import random
        
        # Simulate processing delay
        import time
        time.sleep(1.5)
        
        # Random demo results
        mock_results = [
            ("✅ No Tumor Detected (Demo Mode)", 0.95),
            ("⚠ Tumor Detected: Glioma (Demo Mode)", 0.87),
            ("⚠ Tumor Detected: Meningioma (Demo Mode)", 0.89),
            ("⚠ Tumor Detected: Pituitary (Demo Mode)", 0.85),
            ("✅ No Tumor Detected (Demo Mode)", 0.92),
        ]
        
        result, confidence = random.choice(mock_results)
        return result, confidence

# Route for the main page (index.html)
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Check if file is in request
        if 'file' not in request.files:
            return render_template('index.html', 
                                 result=None, 
                                 error="No file selected",
                                 mode="demo" if not model_loaded else "real")
        
        file = request.files['file']
        
        # Check if file is selected
        if file.filename == '':
            return render_template('index.html', 
                                 result=None, 
                                 error="No file selected",
                                 mode="demo" if not model_loaded else "real")
        
        # Check file extension
        allowed_extensions = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
        if '.' not in file.filename or file.filename.rsplit('.', 1)[1].lower() not in allowed_extensions:
            return render_template('index.html', 
                                 result=None, 
                                 error="Invalid file type. Please upload an image (PNG, JPG, JPEG, GIF, BMP).",
                                 mode="demo" if not model_loaded else "real")
        
        try:
            # Save the file with a secure filename
            import uuid
            from werkzeug.utils import secure_filename
            
            # Generate unique filename to prevent overwrites
            original_filename = secure_filename(file.filename)
            unique_id = str(uuid.uuid4())[:8]  # Short unique ID
            filename = f"{unique_id}_{original_filename}"
            
            file_location = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_location)
            
            print(f"📤 Uploaded: {filename}")

            # Predict the tumor
            result, confidence = predict_tumor(file_location)

            # Return result with image
            return render_template('index.html', 
                                 result=result, 
                                 confidence=f"{confidence*100:.2f}%", 
                                 filename=filename,
                                 mode="demo" if not model_loaded else "real",
                                 error=None)

        except Exception as e:
            print(f"❌ Error processing file: {e}")
            return render_template('index.html', 
                                 result=None, 
                                 error=f"Error processing file: {str(e)}",
                                 mode="demo" if not model_loaded else "real")

    return render_template('index.html', 
                         result=None, 
                         filename=None,
                         mode="demo" if not model_loaded else "real",
                         error=None)

# Route to serve uploaded files
@app.route('/uploads/<filename>')
def get_uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    print("\n" + "="*50)
    print(f"System Status: {'REAL MODE' if model_loaded else 'DEMO MODE'}")
    print(f"Upload folder: {os.path.abspath(UPLOAD_FOLDER)}")
    print("="*50)
    print("✅ Flask app is ready!")
    print("🌐 Open your browser and go to: http://127.0.0.1:5000")
    print("="*50 + "\n")
    
    app.run(debug=True, host='127.0.0.1', port=5000)