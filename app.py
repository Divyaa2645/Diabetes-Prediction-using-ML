from flask import Flask, request, render_template
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model
model = joblib.load('model.pkl')

# Define the prediction function
def predict_output(age, bmi, glucose):
    input_data = np.array([[age, bmi, glucose]])
    prediction = model.predict(input_data)
    return prediction[0]

# Route for the home page
@app.route('/')
def home():
    return render_template('index.html')

# Route for making predictions
@app.route('/predict', methods=['POST'])
def predict():
    age = float(request.form['age'])
    bmi = float(request.form['bmi'])
    glucose = float(request.form['glucose'])
    
    prediction = predict_output(age, bmi, glucose)
    
    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
