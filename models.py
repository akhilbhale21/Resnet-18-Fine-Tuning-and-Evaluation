import torch
import torch.nn as nn
from torchvision import models

class ResNet18_ASL(nn.Module):
    """
    ResNet-18 model for ASL Alphabet classification.
    """
    def __init__(self, num_classes=29, pretrained=True, policy='S-A'):
        """
        Args:
            num_classes (int): Number of output classes (29 for ASL).
            pretrained (bool): Whether to use ImageNet pretrained weights.
            policy (str): Freezing policy - 'T-A', 'T-B', 'T-C', or 'S-A'.
        """
        super(ResNet18_ASL, self).__init__()
        
        ## Load ResNet-18
        if pretrained:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            self.model = models.resnet18(weights=weights)
        else:
            self.model = models.resnet18(weights=None)

        ## Replace the final fully connected layer for ASL classes
        ## New fc: 512 -> 29 (ASL classes)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)
        
        self.policy = policy
        self._apply_policy()

    def _apply_policy(self):
        """
        
        Applies the following policies:
        - S-A: Train from scratch (all layers trainable)
        - T-A: Head-only (only fc trainable)
        - T-B: Last block (layer4 + fc trainable)
        - T-C: Progressive (layer3 + layer4 + fc trainable)
        """
        if self.policy == 'S-A':
            ## Train from scratch: Unfreeze everything
            for param in self.model.parameters():
                param.requires_grad = True
                
        elif self.policy == 'T-A':
            ## Head-only: Freeze everything except fc
            for param in self.model.parameters():
                param.requires_grad = False
            for param in self.model.fc.parameters():
                param.requires_grad = True
                
        elif self.policy == 'T-B':
            ## Train layer4 + fc
            
            ## First freeze everything
            for param in self.model.parameters():
                param.requires_grad = False
                
            ## Unfreeze layer4
            for param in self.model.layer4.parameters():
                param.requires_grad = True
                
            ## Unfreeze fc
            for param in self.model.fc.parameters():
                param.requires_grad = True
                
        elif self.policy == 'T-C':
            ## Progressive: Unfreeze layer3 + layer4 + fc
            
            ## First freeze everything
            for param in self.model.parameters():
                param.requires_grad = False
                
            ## Unfreeze layer3
            for param in self.model.layer3.parameters():
                param.requires_grad = True
                
            ## Unfreeze layer4
            for param in self.model.layer4.parameters():
                param.requires_grad = True
                
            ## Unfreeze fc
            for param in self.model.fc.parameters():
                param.requires_grad = True
        
        else:
            raise ValueError(f"Unknown policy: {self.policy}")

    def train(self, mode=True):
        """
        Keep BatchNorm layers in eval mode for frozen parts, prevents running-stat drift.
        """
        super().train(mode)
        
        if mode and self.policy != 'S-A':
            if self.policy == 'T-A':
                ## Everything except fc is frozen, so set all BatchNorm layers to eval
                for module in [self.model.conv1, self.model.bn1, 
                               self.model.layer1, self.model.layer2, 
                               self.model.layer3, self.model.layer4]:
                    for m in module.modules():
                        if isinstance(m, nn.BatchNorm2d):
                            m.eval()
                            
            elif self.policy == 'T-B':
                ## Stem + layer1-3 are frozen
                for module in [self.model.conv1, self.model.bn1,
                               self.model.layer1, self.model.layer2, 
                               self.model.layer3]:
                    for m in module.modules():
                        if isinstance(m, nn.BatchNorm2d):
                            m.eval()
                            
            elif self.policy == 'T-C':
                ## Stem + layer1-2 are frozen
                for module in [self.model.conv1, self.model.bn1,
                               self.model.layer1, self.model.layer2]:
                    for m in module.modules():
                        if isinstance(m, nn.BatchNorm2d):
                            m.eval()
        
        return self

    def forward(self, x):
        """Forward pass through the model."""
        return self.model(x)

    def get_trainable_params(self):
        """Returns list of trainable parameters for the optimizer."""
        return [p for p in self.model.parameters() if p.requires_grad]

if __name__ == "__main__":
    ## Test the model instantiation and freezing policies
    print("Testing ResNet-18 ASL model policies...")
    print("=" * 60)
    
    policies = ['T-A', 'T-B', 'T-C', 'S-A']
    
    for policy in policies:
        model = ResNet18_ASL(num_classes=29, policy=policy)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        percentage = (trainable / total) * 100
        
        print(f"\nPolicy {policy}:")
        print(f"  Trainable params: {trainable:,} / {total:,} ({percentage:.2f}%)")
    
    print("\n" + "=" * 60)
    print("Model testing complete!")
