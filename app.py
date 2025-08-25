from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from data_preprocessing import load_and_preprocess_data

app = Flask(__name__)
CORS(app)

# Load the trained model and preprocessing objects
model = tf.keras.models.load_model('models/disease_prediction_model.h5')
_, _, _, _, scaler = load_and_preprocess_data()
label_encoder = LabelEncoder()
label_encoder.classes_ = np.load('models/label_encoder_classes.npy', allow_pickle=True)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    features = np.array([list(data.values())])
    
    # Preprocess the input
    features_scaled = scaler.transform(features)
    
    # Make prediction
    prediction = model.predict(features_scaled)
    predicted_class = label_encoder.inverse_transform([np.argmax(prediction)])[0]
    probability = np.max(prediction)
    
    return jsonify({
        'predicted_disease': predicted_class,
        'probability': float(probability)
    })

if __name__ == '__main__':
    app.run(debug=True)

