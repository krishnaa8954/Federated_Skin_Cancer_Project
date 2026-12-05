import torch
import torch.nn as nn
from torchvision import models

class SkinCancerNet(nn.Module):
    """
    Transfer-Learning Architecture based on ResNet18 for 7-class Dermoscopic Classification.
    Exposes the final convolutional layer for Grad-CAM explainability.
    """
    def __init__(self, num_classes=7, pretrained=True):
        super(SkinCancerNet, self).__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

    def get_target_layer(self):
        return self.backbone.layer4[-1]
