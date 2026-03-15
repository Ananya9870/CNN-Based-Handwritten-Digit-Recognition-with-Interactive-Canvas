"""
=============================================================
  Handwritten Digit Recognition — Complete Project
=============================================================

PIPELINE
--------
1. Load & preprocess the MNIST dataset
2. Define the CNN architecture
3. Train the model
4. Evaluate & visualize results
5. Save model → automatically open drawing canvas

CONTROLS (Drawing Canvas)
--------------------------
  Hold left mouse → draw digit
  SPACE           → predict
  C               → clear canvas
  Q               → quit

INSTALL
-------
  pip install torch torchvision matplotlib numpy opencv-python
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import cv2
import os

BATCH_SIZE    = 64
NUM_EPOCHS    = 5
LEARNING_RATE = 0.001
MODEL_PATH    = "mnist_cnn.pth"
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = torchvision.datasets.MNIST(root='./data', train=True,  download=True, transform=transform)
test_dataset  = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

print(f"Training samples : {len(train_dataset)}")
print(f"Test samples     : {len(test_dataset)}")

def show_sample_images(dataset, n=10):
    fig, axes = plt.subplots(1, n, figsize=(15, 2))
    for i in range(n):
        image, label = dataset[i]
        axes[i].imshow(image.squeeze(), cmap='gray')
        axes[i].set_title(f"Label: {label}", fontsize=8)
        axes[i].axis('off')
    plt.suptitle("Sample MNIST Images", fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig("sample_images.png", dpi=150)
    plt.show()
    print("Saved: sample_images.png")

show_sample_images(train_dataset)

"""
Same CNN used for both training and drawing canvas prediction.
Defined once here — no need to redefine in the canvas section.

Input (1×28×28)
  → Conv1 (32 filters) → ReLU → MaxPool  →  32×13×13
  → Conv2 (64 filters) → ReLU → MaxPool  →  64×5×5
  → Flatten → 1600
  → Dropout(0.25) → FC(128) → ReLU
  → Dropout(0.50) → FC(10)  → logits
"""

class DigitCNN(nn.Module):
    def __init__(self):
        super(DigitCNN, self).__init__()
        self.conv1    = nn.Conv2d(1, 32, kernel_size=3)
        self.relu1    = nn.ReLU()
        self.pool1    = nn.MaxPool2d(2)
        self.conv2    = nn.Conv2d(32, 64, kernel_size=3)
        self.relu2    = nn.ReLU()
        self.pool2    = nn.MaxPool2d(2)
        self.dropout1 = nn.Dropout(p=0.25)
        self.fc1      = nn.Linear(64 * 5 * 5, 128)
        self.relu3    = nn.ReLU()
        self.dropout2 = nn.Dropout(p=0.5)
        self.fc2      = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout1(x)
        x = self.relu3(self.fc1(x))
        x = self.dropout2(x)
        return self.fc2(x)

model = DigitCNN().to(DEVICE)
print("\n── Model Architecture ──")
print(model)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nTrainable parameters: {total_params:,}")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

def train(model, loader, criterion, optimizer, epoch):
    model.train()
    total_loss, correct, total = 0, 0, 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total   += labels.size(0)

        if (batch_idx + 1) % 200 == 0:
            print(f"  Epoch [{epoch+1}/{NUM_EPOCHS}] "
                  f"Step [{batch_idx+1}/{len(loader)}] "
                  f"Loss: {loss.item():.4f}")

    return total_loss / len(loader), 100.0 * correct / total

def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss    = criterion(outputs, labels)
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total   += labels.size(0)

    return total_loss / len(loader), 100.0 * correct / total

train_losses, train_accs = [], []
test_losses,  test_accs  = [], []

print("\n── Training Started ──\n")

for epoch in range(NUM_EPOCHS):
    tr_loss, tr_acc = train(model, train_loader, criterion, optimizer, epoch)
    te_loss, te_acc = evaluate(model, test_loader, criterion)

    train_losses.append(tr_loss)
    train_accs.append(tr_acc)
    test_losses.append(te_loss)
    test_accs.append(te_acc)

    print(f"\nEpoch {epoch+1}/{NUM_EPOCHS} Summary:")
    print(f"  Train Loss: {tr_loss:.4f}  |  Train Acc: {tr_acc:.2f}%")
    print(f"  Test  Loss: {te_loss:.4f}  |  Test  Acc: {te_acc:.2f}%\n")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
epochs_range = range(1, NUM_EPOCHS + 1)

ax1.plot(epochs_range, train_losses, 'b-o', label='Train Loss')
ax1.plot(epochs_range, test_losses,  'r-o', label='Test Loss')
ax1.set_title('Loss over Epochs', fontweight='bold')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
ax1.legend(); ax1.grid(True, alpha=0.3)

ax2.plot(epochs_range, train_accs, 'b-o', label='Train Accuracy')
ax2.plot(epochs_range, test_accs,  'r-o', label='Test Accuracy')
ax2.set_title('Accuracy over Epochs', fontweight='bold')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy (%)')
ax2.legend(); ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("training_curves.png", dpi=150)
plt.show()
print("Saved: training_curves.png")

def show_predictions(model, dataset, n=15):
    model.eval()
    indices = np.random.choice(len(dataset), n, replace=False)
    fig, axes = plt.subplots(3, 5, figsize=(12, 7))
    axes = axes.flatten()

    with torch.no_grad():
        for i, idx in enumerate(indices):
            image, true_label = dataset[idx]
            output     = model(image.unsqueeze(0).to(DEVICE))
            pred_label = output.argmax(dim=1).item()
            axes[i].imshow(image.squeeze(), cmap='gray')
            color = 'green' if pred_label == true_label else 'red'
            axes[i].set_title(f"True: {true_label}\nPred: {pred_label}",
                              color=color, fontsize=9, fontweight='bold')
            axes[i].axis('off')

    plt.suptitle("Model Predictions  (green=correct, red=wrong)",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig("predictions.png", dpi=150)
    plt.show()
    print("Saved: predictions.png")

show_predictions(model, test_dataset)

torch.save(model.state_dict(), MODEL_PATH)
print(f"\nModel saved to: {MODEL_PATH}")

def predict_single(model, dataset, idx=0):
    model.eval()
    image, true_label = dataset[idx]

    with torch.no_grad():
        output        = model(image.unsqueeze(0).to(DEVICE))
        probabilities = torch.softmax(output, dim=1)
        predicted     = output.argmax(dim=1).item()

    print(f"\n── Single Prediction ──")
    print(f"True Label     : {true_label}")
    print(f"Predicted Label: {predicted}")
    print(f"Confidence     : {probabilities[0][predicted].item()*100:.2f}%")
    print("\nAll class probabilities:")
    for digit, prob in enumerate(probabilities[0]):
        bar = '█' * int(prob.item() * 40)
        print(f"  {digit}: {bar:<40} {prob.item()*100:.2f}%")

predict_single(model, test_dataset, idx=7)

print(f"\n✅ Training complete! Final Test Accuracy: {test_accs[-1]:.2f}%")

"""
Training is done. Now the same trained model is used directly
in the drawing canvas — no reload needed, model is already in memory.
"""

def preprocess_drawing(img):
    """Convert canvas drawing to the format the model expects."""
    # Resize to 28×28
    resized = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)

    # Safety invert: if background is mostly white, flip it
    if np.mean(resized) > 127:
        resized = cv2.bitwise_not(resized)

    # Normalize exactly like training data
    normalized = resized.astype(np.float32) / 255.0
    normalized = (normalized - 0.1307) / 0.3081

    # Shape: (1, 1, 28, 28)
    tensor = torch.tensor(normalized).unsqueeze(0).unsqueeze(0).to(DEVICE)
    return tensor, resized

def canvas_predict(tensor):
    """Run inference on the drawn digit."""
    model.eval()
    with torch.no_grad():
        output        = model(tensor)
        probabilities = torch.softmax(output, dim=1)[0]
        predicted     = output.argmax(dim=1).item()
        confidence    = probabilities[predicted].item() * 100
    return predicted, confidence, probabilities.cpu().numpy()

def print_canvas_prediction(predicted, confidence, probs):
    print("\n" + "─" * 45)
    print(f"  Predicted Digit : {predicted}")
    print(f"  Confidence      : {confidence:.2f}%")
    print("\n  All probabilities:")
    for digit, prob in enumerate(probs):
        bar    = "█" * int(prob * 30)
        marker = " ←" if digit == predicted else ""
        print(f"  {digit}: {bar:<30} {prob*100:5.1f}%{marker}")
    print("─" * 45 + "\n")

def draw_overlay(canvas, predicted, confidence):
    """Overlay prediction result at the bottom of the canvas window."""
    display = canvas.copy()
    overlay = display.copy()
    cv2.rectangle(overlay, (0, 360), (400, 400), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.7, display, 0.3, 0, display)

    cv2.putText(display, f"Digit: {predicted}",
                (10, 390), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

    color = (100, 255, 100) if confidence > 80 else \
            (100, 255, 255) if confidence > 50 else (100, 100, 255)
    cv2.putText(display, f"{confidence:.1f}%",
                (250, 390), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
    return display

def run_drawing_canvas():
    print("\n" + "=" * 45)
    print("  Drawing Canvas — Try your trained model!")
    print("  Hold left mouse → draw")
    print("  SPACE           → predict")
    print("  C               → clear")
    print("  Q               → quit")
    print("=" * 45 + "\n")

    CANVAS_SIZE  = 400
    BRUSH_RADIUS = 18

    canvas           = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)
    drawing          = False
    prev_x, prev_y   = None, None
    display_canvas   = canvas.copy()
    predicted_result = None

    def mouse_callback(event, x, y, flags, param):
        nonlocal drawing, prev_x, prev_y, canvas, display_canvas

        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            prev_x, prev_y = x, y

        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            cv2.circle(canvas, (x, y), BRUSH_RADIUS, 255, -1)
            if prev_x is not None:
                cv2.line(canvas, (prev_x, prev_y), (x, y), 255, BRUSH_RADIUS * 2)
            prev_x, prev_y = x, y
            display_canvas = canvas.copy()

        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            prev_x, prev_y = None, None

    cv2.namedWindow("Draw a Digit")
    cv2.setMouseCallback("Draw a Digit", mouse_callback)

    # Hint text on blank canvas
    hint = canvas.copy()
    cv2.putText(hint, "Draw a digit (0-9)",
                (60, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 120, 1)
    cv2.putText(hint, "SPACE=predict  C=clear  Q=quit",
                (30, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 80, 1)
    display_canvas = hint

    while True:
        show = cv2.cvtColor(display_canvas, cv2.COLOR_GRAY2BGR)

        if predicted_result is not None:
            pred, conf = predicted_result
            show = draw_overlay(show, pred, conf)

        cv2.imshow("Draw a Digit", show)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("Canvas closed. Bye!")
            break

        elif key == ord('c'):
            canvas           = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)
            display_canvas   = canvas.copy()
            predicted_result = None
            print("Canvas cleared.")

        elif key == ord(' '):
            if canvas.max() == 0:
                print("Canvas is empty — draw something first.")
                continue

            tensor, resized  = preprocess_drawing(canvas)
            predicted, confidence, probs = canvas_predict(tensor)
            predicted_result = (predicted, confidence)
            print_canvas_prediction(predicted, confidence, probs)

            # Small window: what the model actually sees (28×28)
            preview = cv2.resize(resized, (140, 140), interpolation=cv2.INTER_NEAREST)
            cv2.imshow("28x28 Preview (model input)", preview)
            display_canvas = canvas.copy()

    cv2.destroyAllWindows()

run_drawing_canvas()