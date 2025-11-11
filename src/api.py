from flask import Flask, request, jsonify
import pandas as pd
from model import SalesModel

app = Flask(__name__)
model = SalesModel()
model.load_model()

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if 'features' not in data:
        return jsonify({'error': 'Missing features'}), 400
    X = pd.DataFrame(data['features'])
    predictions = model.predict(X)
    return jsonify({'predictions': predictions.tolist()})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
