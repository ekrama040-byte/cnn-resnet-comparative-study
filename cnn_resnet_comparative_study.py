import time
from multiprocessing import freeze_support

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. SETUP ENVIRONMENT AND HYPERPARAMETERS
# ==========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 128
LEARNING_RATE = 0.1
EPOCHS = 10

print(f"Using execution hardware device: {device}")

# ==========================================
# DATA PREPROCESSING
# ==========================================

transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2023, 0.1994, 0.2010)
    ),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2023, 0.1994, 0.2010)
    ),
])

# Uses the dataset already stored in ./data
trainset = torchvision.datasets.CIFAR10(
    root="./data",
    train=True,
    download=False,
    transform=transform_train,
)

testset = torchvision.datasets.CIFAR10(
    root="./data",
    train=False,
    download=False,
    transform=transform_test,
)

# Windows fix
trainloader = DataLoader(
    trainset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
)

testloader = DataLoader(
    testset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

CIFAR10_CLASSES = (
    "plane",
    "car",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

# ==========================================
# PLAIN BLOCK
# ==========================================

class PlainBlock(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)

        return x


# ==========================================
# RESIDUAL BLOCK
# ==========================================

class CustomResidualBlock(nn.Module):

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):

        residual = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += residual
        out = self.relu(out)

        return out

# ==========================================
# 3. NETWORK ARCHITECTURES
# ==========================================

class PlainCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(
            3,
            32,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        self.bn = nn.BatchNorm2d(32)

        self.relu = nn.ReLU(inplace=True)

        self.block1 = PlainBlock(32, 32)

        self.block2 = PlainBlock(32, 64, stride=2)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 10),
        )

    def forward(self, x):

        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)

        x = self.block1(x)
        x = self.block2(x)

        return self.classifier(x)


class ResNetCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv = nn.Conv2d(
            3,
            32,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        self.bn = nn.BatchNorm2d(32)

        self.relu = nn.ReLU(inplace=True)

        self.block1 = CustomResidualBlock(32, 32)

        self.block2 = CustomResidualBlock(32, 64, stride=2)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 10),
        )

    def forward(self, x):

        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)

        x = self.block1(x)
        x = self.block2(x)

        return self.classifier(x)


# ==========================================
# TRAINING FUNCTION
# ==========================================

def train_model(model, train_loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:

        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

        _, predicted = outputs.max(1)

        total += labels.size(0)

        correct += predicted.eq(labels).sum().item()

    return running_loss / total, 100.0 * correct / total


# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate_model(model, test_loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    predictions = []
    targets = []

    with torch.no_grad():

        for inputs, labels in test_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)

            _, predicted = outputs.max(1)

            total += labels.size(0)

            correct += predicted.eq(labels).sum().item()

            predictions.extend(predicted.cpu().numpy())

            targets.extend(labels.cpu().numpy())

    accuracy = 100.0 * correct / total

    return running_loss / total, accuracy, predictions, targets


# ==========================================
# CONFUSION MATRIX
# ==========================================

def generate_native_confusion_matrix(targets, predictions, num_classes=10):

    cm = np.zeros((num_classes, num_classes), dtype=int)

    for t, p in zip(targets, predictions):

        cm[t][p] += 1

    return cm


def plot_confusion_matrix(cm, classes, title, filename):

    plt.figure(figsize=(8, 6))

    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)

    plt.title(title)

    plt.colorbar()

    ticks = np.arange(len(classes))

    plt.xticks(ticks, classes, rotation=45)

    plt.yticks(ticks, classes)

     # Find the maximum value to split the text colors dynamically
    threshold = cm.max() / 2.0

    # Annotate each cell with its numeric value
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], "d"),
                horizontalalignment="center",
                color="white" if cm[i, j] > threshold else "black"
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


# ==========================================
# 4. EXECUTION LOOP
# ==========================================

def run_experiment(model_class, model_name):
    print(f"\n--- Starting Experiment: {model_name} ---")
    model = model_class().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=5e-4)
    
    # Simple learning rate scheduler for stable convergence
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}

    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()
        
        train_loss, train_acc = train_model(model, trainloader, criterion, optimizer)
        test_loss, test_acc, preds, targets = evaluate_model(model, testloader, criterion)
        
        scheduler.step()
        epoch_time = time.time() - start_time

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        print(f"Epoch [{epoch}/{EPOCHS}] ({epoch_time:.1f}s) | "
              f"Train Loss: {train_loss:.4f} Near-Acc: {train_acc:.2f}% | "
              f"Test Loss: {test_loss:.4f} Test Acc: {test_acc:.2f}%")

    # Generate matrix locally without relying on sklearn
    cm = generate_native_confusion_matrix(targets, preds)
    plot_confusion_matrix(cm, CIFAR10_CLASSES, f"Confusion Matrix: {model_name}", f"cm_{model_name.lower()}.png")
    
    return history


if __name__ == "__main__":
    # Required for safe multiprocess data loading on Windows environments
    freeze_support()
    
    # Run comparative pipelines
    plain_history = run_experiment(PlainCNN, "Plain_CNN")
    resnet_history = run_experiment(ResNetCNN, "ResNet_CNN")

    # Plot comparative training trajectories
    plt.figure(figsize=(12, 5))
    
    # Subplot 1: Validation Accuracy Curves
    plt.subplot(1, 2, 1)
    plt.plot(plain_history["test_acc"], label="Plain CNN Test Acc", linestyle="--")
    plt.plot(resnet_history["test_acc"], label="ResNet CNN Test Acc")
    plt.title("Test Accuracy Comparison")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()

    # Subplot 2: Cross Entropy Loss Convergence
    plt.subplot(1, 2, 2)
    plt.plot(plain_history["test_loss"], label="Plain CNN Test Loss", linestyle="--")
    plt.plot(resnet_history["test_loss"], label="ResNet CNN Test Loss")
    plt.title("Test Loss Comparison")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig("performance_comparison.png")
    print("\nAnalysis complete. Graphics saved to disk.")
