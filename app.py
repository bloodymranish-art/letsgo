# app.py
from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd

# Create a Flask app instance
app = Flask(__name__)

# Load the trained CatBoost model from the pickle file
try:
    with open('catboost.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    print("Error: catboost.pkl not found. Please run train_model.py first.")
    model = None

# Define the homepage route
@app.route('/')
def home():
    return render_template('index.html')

# Define the prediction route
@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded.'}), 500

    try:
        # Get the input data from the form
        features = [
            float(request.form['sepal_length']),
            float(request.form['sepal_width']),
            float(request.form['petal_length']),
            float(request.form['petal_width'])
        ]
        
        # Create a DataFrame for the model
        input_df = pd.DataFrame([features], columns=[
            'sepal length (cm)',
            'sepal width (cm)',
            'petal length (cm)',
            'petal width (cm)'
        ])
        
        # Make a prediction
        prediction = model.predict(input_df)
        
        # Get the predicted class name
        iris_species = ['setosa', 'versicolor', 'virginica']
        predicted_species = iris_species[int(prediction)]

        return render_template('index.html', prediction_text=f'The predicted species is {predicted_species}')
    except (ValueError, KeyError) as e:
        return jsonify({'error': f'Invalid input: {e}'}), 400

if __name__ == '__main__':
    app.run(debug=True)
