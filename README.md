# ♻️ Smart Waste Sorting with a Review Bin

## 📌 Project Overview

Smart Waste Sorting with a Review Bin is an AI-powered waste classification system that uses Deep Learning to identify and classify waste images into six categories. It includes a confidence-based human-in-the-loop review mechanism that sends uncertain predictions for manual verification instead of automatically classifying them.

The system aims to improve waste classification reliability through automated image recognition and human verification.

## 🎯 Objectives

- Automate waste classification using Deep Learning.
- Classify waste into six different categories.
- Reduce incorrect automatic classifications using a confidence threshold.
- Enable human verification of uncertain predictions.
- Visualize prediction and review statistics using Power BI.

## 🗂️ Waste Categories

The model classifies waste into the following six categories:

1. Cardboard
2. Glass
3. Metal
4. Paper
5. Plastic
6. Trash

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| PyTorch | Deep Learning |
| TorchVision | Image preprocessing and model utilities |
| MobileNetV3-Small | Image classification |
| PIL | Image processing |
| FastAPI | REST API development |
| Streamlit | User interface |
| Grad-CAM | Model explainability |
| Power BI | Data visualization |

## 📊 Dataset

**Dataset:** TrashNet

- Total Images: 2,527
- Number of Classes: 6
- Training Images: 1,769
- Validation Images: 379
- Testing Images: 379

The dataset contains images of cardboard, glass, metal, paper, plastic, and trash.

## 🧠 Deep Learning Model

Implemented MobileNetV3-Small using PyTorch Transfer Learning for waste image classification.

**Model Performance:**

- Model: MobileNetV3-Small
- Test Accuracy: 88.39%
- Framework: PyTorch

## 🔄 Project Workflow

1. Upload a waste image through the Streamlit application.
2. The trained Deep Learning model processes the image.
3. The model predicts the waste category and confidence score.
4. If confidence is 95% or above, the prediction is accepted automatically.
5. If confidence is below 95%, the prediction is sent to the Review Bin.
6. A human reviewer verifies the prediction and records the correct category.
7. Prediction and review statistics are visualized using Power BI.

## ⭐ Key Features

- Six-class waste image classification.
- MobileNetV3-Small transfer learning.
- 95% confidence-based classification mechanism.
- Human-in-the-loop Review Bin.
- Grad-CAM-based model explainability.
- FastAPI REST endpoints for predictions and review decisions.
- Streamlit-based interactive application.
- Power BI dashboard for prediction and review analytics.

## 📁 Project Structure

```text
Smart-Waste-Sorting-with-a-Review-Bin/
│
├── app/
│   └── streamlit_app.py
│
├── api/
│   └── main.py
│
├── src/
│   ├── train.py
│   ├── predict_image.py
│   └── export_powerbi.py
│
├── models/
│   └── best_waste_model.pth
│
├── notebooks/
│
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: Adjust the structure above to match your actual repository files.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Smart-Waste-Sorting-with-a-Review-Bin.git
```

### 2. Navigate to the Project Folder

```bash
cd Smart-Waste-Sorting-with-a-Review-Bin
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## 🚀 Running the Application

### Start the FastAPI Server

```bash
uvicorn api.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### Start the Streamlit Application

Open another terminal and run:

```bash
streamlit run app/streamlit_app.py
```

*Ensure that the trained model and required project files are available before running the application.*

## 📈 Power BI Dashboard

Power BI is used to visualize prediction and review statistics, providing insights into classification activity and human verification.

## 🔮 Future Enhancements

- Improve classification performance on real-world waste images.
- Expand the training dataset with diverse waste images.
- Improve model generalization under different lighting and background conditions.
- Enhance the review mechanism and classification reliability.
- Explore deployment for practical waste management applications.

## 👩‍💻 Author

**Swarna R**

B.Sc. Data Science Graduate

Interests: Data Analytics, Machine Learning, Deep Learning and Artificial Intelligence.

## 📌 Project Status

Academic Capstone Project – Developed as an end-to-end Deep Learning application with API integration, interactive interface, human review functionality, and data visualization.
