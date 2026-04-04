import torch
import torch.nn as nn
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

from torchvision.models import resnet50, ResNet50_Weights
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights

from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
from tqdm import tqdm

MODEL_NAME = "b4"  

def get_transform(model_name):
    if model_name == "b4":
        size = 380
    else:
        size = 224

    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225)
        )
    ])

# -----------------------------
# CUSTOM CNN (V1/V2/V3)
# -----------------------------
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv_layer = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.fc_layer = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 5)
        )

    def forward(self, x):
        x = self.conv_layer(x)
        x = self.fc_layer(x)
        return x


def load_model(model_name, device):

    if model_name == "cnn":
        model = CNN()
        model.load_state_dict(torch.load("../Model_versions/cnn_v3_best.pth"))

    elif model_name == "resnet":
        model = resnet50(weights=ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 5)
        model.load_state_dict(torch.load("../Model_versions/resnet50_best.pth"))

    elif model_name == "b0":
        model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 5)
        model.load_state_dict(torch.load("../Model_versions/efficientnet_b0_best.pth"))

    elif model_name == "b4":
        model = efficientnet_b4(weights=EfficientNet_B4_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 5)
        model.load_state_dict(torch.load("../Model_versions/efficientnet_b4_best.pth"))

    else:
        raise ValueError("Invalid MODEL_NAME")

    return model.to(device)


def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("Evaluating model:", MODEL_NAME)

    transform = get_transform(MODEL_NAME)

    test_set = ImageFolder("../Dataset/test", transform=transform)
    test_loader = DataLoader(test_set, batch_size=8, shuffle=False)

    class_names = test_set.classes

    model = load_model(MODEL_NAME, device)
    model.eval()

    all_preds = []
    all_labels = []

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(test_loader):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = correct / total
    print(f"\n🔥 Test Accuracy: {accuracy:.4f}")


    cm = confusion_matrix(all_labels, all_preds)
    print("\nConfusion Matrix:\n", cm)

    report = classification_report(all_labels, all_preds, target_names=class_names)
    print("\nClassification Report:\n", report)


if __name__ == "__main__":
    main()