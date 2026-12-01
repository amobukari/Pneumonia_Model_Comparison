# Pneumonia Detection Using Deep Learning

A deep learning-based web application for detecting pneumonia from chest X-ray images using a custom Convolutional Neural Network (CNN) and four pretrained transfer-learning architectures.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red)
![Status](https://img.shields.io/badge/Status-Research%20Project-green)

## 1. Project Overview

Pneumonia is a respiratory infection that affects the lungs and can lead to serious health complications if not detected and treated promptly.

This project focuses on developing and evaluating deep learning models for the automated classification of chest X-ray images into two categories:

- **NORMAL:** Chest X-ray images without visible pneumonia classification.
- **PNEUMONIA:** Chest X-ray images classified as showing pneumonia.

The study develops a custom CNN architecture and compares its performance with four established transfer-learning models. A Streamlit web application was also developed to allow users to upload chest X-ray images and obtain predictions from all five models.

## 2. Research Objectives

The main objectives of this project are to:

1. Develop a custom Convolutional Neural Network for pneumonia detection using chest X-ray images.
2. Implement four transfer-learning models: VGG16, ResNet50, DenseNet121 and InceptionV3.
3. Evaluate the models using accuracy, precision, sensitivity, specificity, F1-score and Area Under the ROC Curve (AUC).
4. Compare the performance of the custom CNN with the pretrained architectures.
5. Develop an interactive Streamlit application for pneumonia prediction and model comparison.

## 3. Models Implemented

The project evaluates five deep learning architectures:

| Model | Approach |
|---|---|
| Custom CNN | Custom-developed convolutional neural network |
| VGG16 | Transfer learning |
| ResNet50 | Transfer learning |
| DenseNet121 | Transfer learning |
| InceptionV3 | Transfer learning |

Each model is evaluated using the same test dataset containing 624 chest X-ray images.

## 4. Dataset

The project uses the Chest X-Ray Images (Pneumonia) dataset available on Kaggle.

**Dataset source:**  
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

The test dataset used in the reported evaluation contains:

| Class | Number of Images |
|---|---:|
| NORMAL | 234 |
| PNEUMONIA | 390 |
| **Total** | **624** |

Expected dataset structure:

```text
dataset/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

The dataset itself is not included in this repository. Download it from Kaggle and organise it using the structure above.

## 5. Model Performance and Evaluation Results

The five models were evaluated on the same 624 test images using a classification threshold of 0.50.

### Performance comparison

| Model | Accuracy | Precision | Sensitivity | Specificity | F1-score | AUC |
|---|---:|---:|---:|---:|---:|---:|
| Custom CNN | 79.81% | 77.62% | 95.13% | 54.27% | 85.48% | 89.66% |
| VGG16 | 81.89% | 78.91% | 96.92% | 56.84% | 87.00% | 93.26% |
| ResNet50 | **84.78%** | **81.86%** | 97.18% | **64.10%** | **88.86%** | 95.59% |
| DenseNet121 | 81.25% | 77.46% | **98.72%** | 52.14% | 86.81% | **96.34%** |
| InceptionV3 | 81.25% | 78.14% | 97.18% | 54.70% | 86.63% | 93.25% |

### Key findings

- ResNet50 achieved the highest accuracy of 84.78%.
- ResNet50 also achieved the highest precision, specificity and F1-score.
- DenseNet121 achieved the highest sensitivity of 98.72%.
- DenseNet121 recorded the highest AUC of 96.34%.
- The custom CNN achieved an accuracy of 79.81% and an AUC of 89.66%.

These results indicate that ResNet50 performed best at the selected classification threshold, while DenseNet121 demonstrated the strongest overall discrimination based on AUC.

## 6. Streamlit Web Application

The project includes an interactive web application developed using Streamlit.

### Application features

- Upload chest X-ray images in JPG, JPEG or PNG format.
- Analyse uploaded images using all five trained models.
- Display individual model predictions.
- Display prediction confidence and pneumonia probability.
- Compare predictions across the five architectures.
- Visualise pneumonia probabilities using a bar chart.
- Display overall model agreement through majority voting.

### Application workflow

1. Upload a chest X-ray image.
2. Click the **Analyse X-ray** button.
3. The application processes the image.
4. All five models generate predictions.
5. The application displays individual results and model comparisons.

## 7. Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow 2.12.0 | Deep learning framework |
| Keras | Model development and loading |
| NumPy | Numerical operations |
| Pandas | Data handling and comparison |
| Pillow (PIL) | Image processing |
| Streamlit | Web application development |
| Scikit-learn | Model evaluation metrics |
| PyCharm | Development environment |
| Git and GitHub | Version control and project hosting |

## 8. Project Structure

```text
Pneumonia_Model_Comparison/
│
├── app.py
│
├── models/
│   ├── custom_cnn_best.keras
│   ├── vgg16_best.keras
│   ├── resnet50_best.keras
│   ├── densenet121_best.keras
│   └── inceptionv3_best.keras
│
├── dataset/
│   └── (Download separately from Kaggle)
│
├── results/
│   ├── five_model_comparison.csv
│   └── five_model_confusion_matrices.csv
│
├── train_custom_cnn.py
├── train_vgg16.py
├── train_resnet50.py
├── train_densenet121.py
├── train_inceptionv3.py
├── evaluate_all_models.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 9. Installation and Setup

### Prerequisites

- Python 3.11
- pip package manager
- Git
- PyCharm or another Python IDE

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/pneumonia-detection-deep-learning.git
```

### Step 2: Navigate into the project

```bash
cd pneumonia-detection-deep-learning
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Download and configure the trained models

Ensure that the five trained `.keras` model files are placed inside the `models/` directory.

Download the dataset separately if you also intend to reproduce model training and evaluation.

### Step 6: Run the Streamlit application

```bash
streamlit run app.py
```

The application should open at:

```text
http://localhost:8501
```

## 10. Deployment

The application can be deployed using Streamlit Community Cloud.

General deployment procedure:

1. Push the project to a GitHub repository.
2. Sign in to Streamlit Community Cloud.
3. Connect your GitHub account.
4. Select the pneumonia detection repository.
5. Set `app.py` as the application entry point.
6. Configure dependencies and model-file access.
7. Deploy the application.

**Note:** The trained model files must be accessible to the deployed application. Large model files may require Git LFS or external model storage.

## 11. Limitations

- The models were evaluated on a specific chest X-ray dataset and may not generalise to every clinical population or imaging environment.
- The evaluation produced false-positive classifications, meaning some NORMAL images were classified as PNEUMONIA.
- Performance may vary with image quality, acquisition equipment and differences in patient populations.
- The application has not been established as a clinically validated diagnostic system.

## 12. Ethical and Medical Disclaimer

This application is developed strictly for academic research, educational demonstration and experimental purposes.

It is not intended to replace professional medical advice, radiological assessment or clinical diagnosis. Predictions should not be used as the sole basis for medical decisions.

## 13. Future Improvements

Potential future developments include:

- Integration of explainable AI techniques such as Grad-CAM.
- Improved false-positive reduction.
- Evaluation on larger and more diverse datasets.
- Model optimisation for faster inference.
- Improved user interface and downloadable prediction reports.
- Further validation in real-world clinical settings.

## 14. Author

**Project:** Early Detection of Pneumonia Using Convolutional Neural Networks and Deep Learning

**Research Area:** Artificial Intelligence, Deep Learning and Medical Image Analysis

**Author:** Bukari Amo

**Institution:** Ghana Communication Technology University (GCTU)

---

*Developed as an academic research project exploring the application of deep learning to pneumonia detection using chest X-ray images.*
