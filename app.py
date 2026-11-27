from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)
model = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return "Flask ML API is live on AWS EC2!"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['data']
    prediction = model.predict([np.array(data)])
    return jsonify({'prediction': prediction.tolist()})

if __name__ == "__main__":
    app.run(host='0.0.0.0')