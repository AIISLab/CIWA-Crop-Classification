from torch import nn
from torchvision.models import resnet50, ResNet50_Weights

"""
ResNet50 model with pretrained weights on ImageNet-1K.
Backbone is kept frozen and a linear head (2048) is trained on top.
"""

class ResNet50(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.backbone = resnet50(
            weights=ResNet50_Weights.IMAGENET1K_V2
        )
        feature_dim = self.backbone.fc.in_features  # 2048
        self.backbone.fc = nn.Identity()
        self.backbone.requires_grad_(False)
        self.backbone.eval()

        self.head = nn.Linear(feature_dim, num_classes)

    # override train to keep backbone frozen
    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        features = self.backbone(x)  # [batch_size, 2048]
        return self.head(features)   # raw class logits
