import joblib

model = joblib.load("models/maternal_model.pkl")

def predict_risk(input_data):
    prediction = model.predict([input_data])[0]
    return prediction