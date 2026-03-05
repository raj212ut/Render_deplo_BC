from flask import Flask, request, render_template
import pickle
import numpy as np

# Load the trained model
model_path = 'model.pkl'
with open(model_path, 'rb') as file:
    model = pickle.load(file)

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Extract data from form (allow decimals)
    # The model expects 30 input features.
    feature_names = [f"feature{i}" for i in range(1, 31)]
    raw_values = []
    for name in feature_names:
        v = request.form.get(name, "").strip()
        raw_values.append(v)

    try:
        features = [float(x) for x in raw_values]
    except ValueError:
        return render_template(
            'index.html',
            prediction_text="Invalid input: please enter numeric values (decimals allowed).",
        )

    final_features = np.array([features], dtype=float)

    # Make prediction
    prediction = model.predict(final_features)
    pred0 = prediction[0]

    # Handle common Keras outputs (scalar or 1-element array)
    try:
        # If prediction is shape (1, 1) or (1,), reduce to scalar
        pred_scalar = float(np.array(pred0).flatten()[0])
        label = "Malignant" if pred_scalar >= 0.5 else "Benign"
        pred_display = f"{label} (score: {pred_scalar:.3f})"
    except Exception:
        pred_display = str(pred0)

    return render_template('index.html', prediction_text=f"Prediction: {pred_display}")

if __name__ == "__main__":
    app.run(debug=True)