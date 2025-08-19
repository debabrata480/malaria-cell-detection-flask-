from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from PIL import Image
import cv2
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Load trained model
model = load_model("C:\\Users\\ASUS\\Desktop\\ml geeks\\malaria  cell detection using cnn\\app\\modelNEW.keras")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file uploaded"

    file = request.files['file']
    if file.filename == '':
        return "No file selected"

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # Preprocess image
    image = cv2.imread(filepath)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # convert to RGB
    image = Image.fromarray(image)
    image = image.resize((64, 64))

# Convert to array and add batch dimension
    img_array = np.array(image)
    img_array = np.expand_dims(img_array, axis=0)  # shape becomes (1, 64, 64, 3)


    # Prediction
    prediction = model.predict(img_array)
    result = "Uninfected" if prediction[0][0] < 0.5 else "Parasitized"

    return render_template("result.html", Prediction=result, img_path=filepath)

if __name__ == "__main__":
    app.run(debug=True)
