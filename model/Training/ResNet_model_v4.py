import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from tqdm import tqdm
import torchvision.models as models

# -----------------------------
# TRANSFORMS
# -----------------------------
train_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
)

val_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
)

# -----------------------------
# PATHS
# -----------------------------
train_path = "./Dataset/train"
val_path = "./Dataset/val"


# -----------------------------
# MAIN
# -----------------------------
def main():

    # DATASET
    train_set = ImageFolder(train_path, transform=train_transform)
    val_set = ImageFolder(val_path, transform=val_transform)

    train_loader = DataLoader(
        train_set, batch_size=32, shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_set, batch_size=32, shuffle=False, num_workers=4, pin_memory=True
    )

    # DEVICE
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # -----------------------------
    # LOAD PRETRAINED MODEL
    # -----------------------------
    model = models.resnet50(pretrained=True)

    # Freeze all layers
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze last block (important)
    for param in model.layer4.parameters():
        param.requires_grad = True

    # Replace final layer
    model.fc = nn.Linear(model.fc.in_features, 5)

    model = model.to(device)

    # -----------------------------
    # CLASS WEIGHTS (IMPORTANT)
    # -----------------------------
    class_counts = [len([y for _, y in train_set.samples if y == i]) for i in range(5)]
    class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
    class_weights = class_weights / class_weights.sum()
    class_weights = class_weights.to(device)

    print("Class counts:", class_counts)
    print("Class weights:", class_weights)

    # LOSS + OPTIMIZER
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=0.0001
    )

    # -----------------------------
    # EARLY STOPPING
    # -----------------------------
    best_val_acc = 0
    patience = 2
    counter = 0

    # -----------------------------
    # TRAINING
    # -----------------------------
    epochs = 10

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")

        # -------- TRAIN --------
        model.train()
        train_loss = 0
        correct = 0
        total = 0

        for images, labels in tqdm(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total
        train_loss /= len(train_loader)

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")

        # -------- VALIDATION --------
        model.eval()
        val_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in tqdm(val_loader):
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()

                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total
        val_loss /= len(val_loader)

        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        # -------- EARLY STOPPING --------
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            counter = 0

            torch.save(model.state_dict(), "resnet50_best.pth")
            print("Best model saved!")

        else:
            counter += 1
            print(f"No improvement ({counter}/{patience})")

            if counter >= patience:
                print("Early stopping triggered!")
                break

    print("\nTraining Complete!")


if __name__ == "__main__":
    main()
