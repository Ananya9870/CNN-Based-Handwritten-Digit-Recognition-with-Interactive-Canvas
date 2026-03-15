# CNN-Based Handwritten Digit Recognition with Interactive Canvas

An end-to-end Deep Learning project that trains a **Convolutional Neural Network (CNN)** on the **MNIST dataset** to recognize handwritten digits (0–9).  
The project also includes an **interactive drawing canvas** where users can draw digits with a mouse and get **real-time predictions with confidence scores** from the trained model.

This project demonstrates the **complete machine learning pipeline** including data preprocessing, model training, evaluation, visualization, and real-time inference.

---

# Project Overview

Handwritten digit recognition is a classic problem in computer vision and deep learning.  
This project implements a CNN model using **PyTorch** to classify handwritten digits from the MNIST dataset.

In addition to training the model, the system provides an **interactive OpenCV-based drawing interface** where users can:

- Draw digits 
- Run predictions using the trained model
- View prediction confidence
- See the exact 28×28 image that the model receives

The project is designed to demonstrate **both machine learning training workflow and practical model deployment for inference**.

---

# Key Features

- CNN model trained on **MNIST dataset**
- **Deep learning pipeline implementation**
- **Real-time digit prediction**
- **Interactive drawing canvas using OpenCV**
- Visualization of:
  - Sample dataset images
  - Training loss and accuracy curves
  - Model predictions
- Probability distribution for all digits (0–9)
- Canvas preview showing **model input image**
- GPU support using CUDA (if available)

---

# Tech Stack
### Programming Language
- Python 3
### Deep Learning Framework
- PyTorch
### Computer Vision
- OpenCV
### Data Handling
- NumPy
- Torchvision
### Visualization
- Matplotlib

---

# Libraries Used

| Library | Purpose |
|------|------|
| torch | Deep learning model training |
| torchvision | Loading MNIST dataset |
| numpy | Numerical operations |
| matplotlib | Visualization of training results |
| opencv-python | Interactive drawing canvas |
| torch.optim | Model optimization |
| torch.nn | Neural network layers |

---

# Dataset

### MNIST Dataset
The project uses the **MNIST handwritten digit dataset**, which contains:

| Property | Value |
|------|------|
| Training Images | 60,000 |
| Test Images | 10,000 |
| Image Size | 28 × 28 |
| Classes | 10 digits (0–9) |

Each image represents a grayscale handwritten digit.
Dataset is automatically downloaded using `torchvision`.

---

# Model Architecture
The CNN architecture used in this project:
Input Image (1 × 28 × 28)

↓
Conv2D (32 filters, kernel=3)
↓
ReLU
↓
MaxPool (2×2)

↓
Conv2D (64 filters, kernel=3)
↓
ReLU
↓
MaxPool (2×2)

↓
Flatten

↓
Dropout (0.25)

↓
Fully Connected Layer (128 neurons)
↓
ReLU

↓
Dropout (0.5)

↓
Output Layer (10 neurons)

↓
Softmax (Prediction Probabilities)


---

# Project Workflow

The project follows a **complete deep learning pipeline**:
### 1. Dataset Loading
- MNIST dataset is downloaded automatically.
- Images are normalized.

### 2. Data Preprocessing
Steps applied:
- Convert images to tensor
- Normalize pixel values
- Prepare training and testing dataloaders

### 3. Model Building
A CNN architecture is defined using PyTorch.

### 4. Model Training
The model is trained using:

- **Loss Function:** CrossEntropyLoss  
- **Optimizer:** Adam  
- **Epochs:** 5  
- **Batch Size:** 64  

Training logs show loss and accuracy for each epoch.

### 5. Model Evaluation
The trained model is evaluated on the test dataset.

Metrics measured:
- Test accuracy
- Test loss

### 6. Visualization
The project generates:

- Sample dataset images
- Training loss curves
- Training accuracy curves
- Model prediction examples

### 7. Model Saving
After training, the model is saved as:
mnist_cnn.pth

### 8. Interactive Canvas Prediction
Users can draw digits and run predictions using the trained model.

---

# Interactive Drawing Canvas

After training, the program launches a **drawing canvas** where users can test the model.

### Controls

| Key | Action |
|----|----|
| Left Mouse Button | Draw digit |
| Space | Predict digit |
| C | Clear canvas |
| Q | Quit application |

### What Happens Internally

1. Canvas drawing is captured.
2. Image is resized to **28×28 pixels**.
3. Image is normalized.
4. Converted into tensor.
5. Passed through trained CNN.
6. Prediction and confidence are displayed.

---

# Output Examples

The project generates the following outputs:

### Sample Dataset Visualization

sample_images.png


### Training Graphs

training_curves.png


### Model Predictions

predictions.png


### Terminal Output Example


Predicted Digit : 7
Confidence : 98.42%

All probabilities:
0: █████░░░░░░░░░░░░░░░░░░ 12.3%
1: ████████████████████ 87.5%
...


---

# Installation

### Clone the repository

```bash
git clone https://github.com/yourusername/digit-recognition-cnn.git
cd digit-recognition-cnn
Install dependencies
pip install torch torchvision matplotlib numpy opencv-python
How to Run

Run the main program:

python digit_recognition.py

The program will:

Download MNIST dataset

Train the CNN model

Show training visualizations

Save the trained model

Launch the drawing canvas

Performance
Typical model performance after training:

Metric	Value
Training Accuracy	~99%
Test Accuracy	~98%
Results may vary depending on hardware.

Author
Ananya Kriti
Machine Learning Enthusiast 

License
This project is open-source and available under the MIT License.
