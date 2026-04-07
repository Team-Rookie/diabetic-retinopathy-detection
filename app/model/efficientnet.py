import torch.nn as nn
from torchvision.models import efficientnet_b0, efficientnet_b4


class EfficientNetB0(nn.Module):
    def __init__(self, num_classes: int = 5):
        super().__init__()

        self.model = efficientnet_b0(weights=None)

        # Replace classifier EXACTLY like training
        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)


class EfficientNetB4(nn.Module):
    def __init__(self, num_classes: int = 5):
        super().__init__()

        self.model = efficientnet_b4(weights=None)

        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)
