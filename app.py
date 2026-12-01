
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path

from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.applications.inception_v3 import preprocess_input as inception_preprocess


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Pneumonia Detection System",
    page_icon="🩺",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_CONFIG = {
    "Custom CNN": {
        "file": "custom_cnn_best.keras",
        "preprocess": None
    },
    "VGG16": {
        "file": "vgg16_best.keras",
        "preprocess": None
    },
    "ResNet50": {
        "file": "resnet50_best.keras",
        "preprocess": resnet_preprocess
    },
    "DenseNet121": {
        "file": "densenet121_best.keras",
        "preprocess": densenet_preprocess
    },
    "InceptionV3": {
        "file": "inceptionv3_best.keras",
        "preprocess": inception_preprocess
    }
}


# --------------------------------------------------
# LOAD TRAINED MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():
    loaded_models = {}

    for name, config in MODEL_CONFIG.items():
        model_path = MODEL_DIR / config["file"]

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        loaded_models[name] = tf.keras.models.load_model(
            str(model_path),
            compile=False
        )

    return loaded_models


# --------------------------------------------------
# IMAGE PREPARATION
# --------------------------------------------------

def prepare_image(uploaded_image):
    image = Image.open(uploaded_image).convert("RGB")
    image = image.resize((224, 224))

    image_array = np.asarray(image, dtype=np.float32)

    # Shape: (1, 224, 224, 3)
    image_array = np.expand_dims(image_array, axis=0)

    return image, image_array


# --------------------------------------------------
# MODEL PREDICTION
# --------------------------------------------------

def predict_image(model, image_array, preprocess_fn=None):

    # VGG16 has preprocessing embedded in its saved model.
    # Custom CNN uses raw pixel values.
    # The other three models use external preprocessing.

    if preprocess_fn is not None:
        input_array = preprocess_fn(image_array.copy())
    else:
        input_array = image_array.copy()

    predictions = model.predict(input_array, verbose=0)

    # Two-class softmax output
    if predictions.shape[-1] == 2:
        pneumonia_probability = float(predictions[0][1])

    # Single sigmoid output
    else:
        pneumonia_probability = float(predictions[0][0])

    # Use the same 0.50 threshold as the evaluation
    if pneumonia_probability >= 0.50:
        predicted_class = "PNEUMONIA"
    else:
        predicted_class = "NORMAL"

    confidence = (
        pneumonia_probability
        if predicted_class == "PNEUMONIA"
        else 1 - pneumonia_probability
    )

    return predicted_class, confidence, pneumonia_probability


# --------------------------------------------------
# USER INTERFACE
# --------------------------------------------------

st.title("🩺 GHANA COMMUNICATION TECHNOLOGY UNIVERSITY CLINIC"
         "    Pneumonia Detection Using Deep Learning")


st.write(
    """
    Upload a chest X-ray image to analyse it using five
    deep learning models trained for pneumonia detection.
    """
)

st.info(
    "This application is an academic research prototype. "
    "Its predictions are not a substitute for professional "
    "medical diagnosis."
)

uploaded_file = st.file_uploader(
    "Upload a chest X-ray image",
    type=["jpg", "jpeg", "png"]
)


# --------------------------------------------------
# PROCESS UPLOADED IMAGE
# --------------------------------------------------

if uploaded_file is not None:

    image, image_array = prepare_image(uploaded_file)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Uploaded X-ray")
        st.image(image, use_column_width=True)

    with col2:
        st.subheader("Model Analysis")

        if st.button("Analyse X-ray", type="primary"):

            try:
                with st.spinner("Loading models and analysing image..."):

                    models = load_models()
                    results = []

                    for model_name, model in models.items():

                        config = MODEL_CONFIG[model_name]

                        predicted_class, confidence, pneumonia_probability = (
                            predict_image(
                                model,
                                image_array,
                                config["preprocess"]
                            )
                        )

                        results.append({
                            "Model": model_name,
                            "Prediction": predicted_class,
                            "Confidence (%)": round(
                                confidence * 100, 2
                            ),
                            "Pneumonia Probability (%)": round(
                                pneumonia_probability * 100, 2
                            )
                        })

                st.success("Analysis completed successfully!")

                st.subheader("Individual Model Predictions")

                for result in results:

                    if result["Prediction"] == "PNEUMONIA":
                        st.error(
                            f'{result["Model"]}: PNEUMONIA '
                            f'({result["Confidence (%)"]}%)'
                        )
                    else:
                        st.success(
                            f'{result["Model"]}: NORMAL '
                            f'({result["Confidence (%)"]}%)'
                        )

                st.subheader("Five-Model Comparison")

                results_df = pd.DataFrame(results)

                st.dataframe(
                    results_df,
                    use_container_width=True
                )

                st.subheader("Pneumonia Probability Comparison")

                chart_data = results_df.set_index("Model")[
                    "Pneumonia Probability (%)"
                ]

                st.bar_chart(chart_data)

                pneumonia_votes = sum(
                    1 for result in results
                    if result["Prediction"] == "PNEUMONIA"
                )

                normal_votes = len(results) - pneumonia_votes

                st.subheader("Overall Model Agreement")

                st.metric(
                    "Models predicting PNEUMONIA",
                    pneumonia_votes
                )

                st.metric(
                    "Models predicting NORMAL",
                    normal_votes
                )

                if pneumonia_votes > normal_votes:
                    st.warning(
                        "Most models predicted PNEUMONIA. "
                        "This is a model-voting result, not a medical diagnosis."
                    )
                elif normal_votes > pneumonia_votes:
                    st.success(
                        "Most models predicted NORMAL. "
                        "This is a model-voting result, not a medical diagnosis."
                    )
                else:
                    st.warning(
                        "The models are equally divided."
                    )

            except Exception as error:
                st.exception(error)
