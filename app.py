import gradio as gr
import pickle
import numpy as np

with open("diabetes_rf_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

def predict(Pregnancies, Glucose, BloodPressure, SkinThickness,
            Insulin, BMI, DiabetesPedigreeFunction, Age):

    data = np.array([[Pregnancies, Glucose, BloodPressure,
                      SkinThickness, Insulin, BMI,
                      DiabetesPedigreeFunction, Age]])

    result = model.predict(data)[0]
    return "Diabetic" if result == 1 else "Not Diabetic"

app = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Pregnancies"),
        gr.Number(label="Glucose"),
        gr.Number(label="Blood Pressure"),
        gr.Number(label="Skin Thickness"),
        gr.Number(label="Insulin"),
        gr.Number(label="BMI"),
        gr.Number(label="Diabetes Pedigree Function"),
        gr.Number(label="Age")
    ],
    outputs="text",
    title="Diabetes Prediction App"
)

app.launch(share=True)
