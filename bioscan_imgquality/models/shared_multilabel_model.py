# import torch
# import torch.nn as nn
# import torchvision.models as models
# from torchvision.models import ResNet18_Weights


# class DualStreamModel(nn.Module):
#     def __init__(self, num_classes, dropout=0.5):
#         super().__init__()
        
#         resnet1 = models.resnet18(weights=ResNet18_Weights.DEFAULT)
#         resnet2 = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        
#         self.uncropped_stream = nn.Sequential(*list(resnet1.children())[:-1])
#         self.cropped_stream = nn.Sequential(*list(resnet2.children())[:-1])
        
#         self.fusion = nn.Sequential(
#             nn.Linear(1024, 512),
#             nn.ReLU(),
#             nn.Dropout(dropout),
#         )
        
#         self.classifier = nn.Linear(512, num_classes)
    
#     def forward(self, uncropped, cropped):
#         feat1 = self.uncropped_stream(uncropped).flatten(1)
#         feat2 = self.cropped_stream(cropped).flatten(1)
#         combined = torch.cat([feat1, feat2], dim=1)
#         fused = self.fusion(combined)
#         return self.classifier(fused)


import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights

class SharedDualResNet(nn.Module):
    def __init__(self, num_classes, dropout=0.5):
        super().__init__()
        
        # Initialize ResNet18 backbone
        resnet = models.resnet18(weights=ResNet18_Weights.DEFAULT)

        # Freeze early layers
        for param in resnet.parameters():
            param.requires_grad = False
        # Unfreeze layer3
        for param in resnet.layer3.parameters():
            param.requires_grad = True

        # Remove original fc
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])  # outputs 512-dim

        # MLP
        self.fusion = nn.Sequential(
            nn.Linear(512*2, 512),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # prediction head
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, uncropped, cropped):
        feat1 = self.backbone(uncropped).flatten(1)
        feat2 = self.backbone(cropped).flatten(1)
        combined = torch.cat([feat1, feat2], dim=1)
        fused = self.fusion(combined)
        return self.classifier(fused)
