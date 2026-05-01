from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from transformers import pipeline

import numpy as np
import json
import os

# initialize app
app = Flask(__name__)

# initialize model
global model, labels
print("Loading model from model/model.h5...")
model = load_model("model/model.h5")
print("Model loaded successfully!")

# Initialize LLM generator
print("Loading AI Explanation Model (GPT-2)... This may take a minute on first run.")
generator = pipeline("text-generation", model="gpt2")
print("AI Model loaded!")

# Load the class labels
if os.path.exists("model/labels.json"):
    with open("model/labels.json", "r") as f:
        labels = json.load(f)
else:
    # Fallback generic labels if file doesn't exist
    labels = {str(i): f"Class {i}" for i in range(23)}

# home page
@app.route('/')
def index():
    return render_template("index.html")

# upload + prediction
@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST' and 'photo' in request.files:
        file = request.files['photo']
        
        if file.filename != '':
            filename = secure_filename(file.filename)
            filepath = os.path.join('.', filename)
            file.save(filepath)

            # rename to static/output.png so it can be served to the frontend
            if os.path.exists('./static/output.png'):
                os.remove('./static/output.png')
            os.rename(filepath, './static/output.png')

    # load and preprocess image
    # Note: the training script uses rescale=1./255, so we apply the same preprocessing
    img = image.load_img('./static/output.png', target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)  # MobileNetV2 preprocessing

    # prediction
    out = model.predict(x)[0]
    
    # Get top 3 predictions
    top_indices = out.argsort()[-3:][::-1]
    
    # Clean up the label name to look nice (e.g. "Corn_(maize)___healthy" -> "Corn (Maize) - Healthy")
    def clean_label(label):
        return label.replace("___", " - ").replace("_", " ").title()

    # Extract details
    s1 = clean_label(labels[str(top_indices[0])])
    s2 = f"{out[top_indices[0]] * 100:.1f}"
    
    s3 = clean_label(labels[str(top_indices[1])])
    s4 = f"{out[top_indices[1]] * 100:.1f}"
    
    s5 = clean_label(labels[str(top_indices[2])])
    s6 = f"{out[top_indices[2]] * 100:.1f}"

    print(f"Predictions: {s1} ({s2}%), {s3} ({s4}%), {s5} ({s6}%)")

    # Generate AI explanation
    try:
        prompt = f"The plant disease {s1} is commonly known to"
        explanation_raw = generator(prompt, max_length=100, num_return_sequences=1)[0]['generated_text']
        # Clean up the text a bit to remove the prompt part if it repeats
        explanation = explanation_raw.replace(prompt, f"{s1} is known to").strip() + "..."
    except Exception as e:
        print(f"LLM Error: {e}")
        explanation = "AI explanation unavailable at the moment."

    return render_template("index2.html",
                           s1=s1, s2=s2,
                           s3=s3, s4=s4,
                           s5=s5, s6=s6,
                           explanation=explanation)

# run app
if __name__ == "__main__":
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)