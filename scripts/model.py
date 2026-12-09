import json
import os

import torch
from torchvision.models import resnet18, ResNet18_Weights
import torch.nn as nn
import torch.nn.functional as F

def conv_block(c_in, c_out, kernel_size=(3,3), padding=(1,1), stride=(1,1)):
    """conv 3x3 → batch norm → ReLU → max pool 2x2 (halves height and width)"""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=kernel_size, padding=padding, stride=stride, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )

class ResnetPretrained(nn.Module):
    """Osnovna arhitektura iz navodil (baseline): ResNet18 + 1x1 konvolucija + globalni max pooling."""
    def __init__(self):
        super(ResnetPretrained, self).__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        # Predtrenirane RGB filtre (64,3,7,7) sestejemo po kanalih -> (64,1,7,7). Za sivinsko sliko (R=G=B)
        # tak filter da enak odziv kot originalni. Utezi moramo prebrati PRED zamenjavo conv1.
        rgb_weights = self.backbone.conv1.weight.detach().clone()
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
        with torch.no_grad():
            self.backbone.conv1.weight.copy_(rgb_weights.sum(dim=1, keepdim=True))
        self.convolution2d = nn.Conv2d(512, 1, kernel_size=(1, 1), stride=(1, 1), bias=True)
        self.fc_maxpool = nn.AdaptiveMaxPool2d((1, 1))

    def forward(self, x):
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = self.convolution2d(x)
        x = self.fc_maxpool(x)
        x = torch.flatten(x, 1)

        return x

class ResnetUntrained(nn.Module):
    """Osnovna arhitektura iz navodil (baseline): ResNet18 + 1x1 konvolucija + globalni max pooling, brez predtreniranih uteži."""
    def __init__(self):
        super(ResnetUntrained, self).__init__()
        self.backbone = resnet18()
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
        self.convolution2d = nn.Conv2d(512, 1, kernel_size=(1, 1), stride=(1, 1), bias=True)
        self.fc_maxpool = nn.AdaptiveMaxPool2d((1, 1))

    def forward(self, x):
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = self.convolution2d(x)
        x = self.fc_maxpool(x)
        x = torch.flatten(x, 1)

        return x

class Resnet_AvgPool(ResnetPretrained):
    """Kot baseline, le da namesto globalnega max poolinga uporabi globalni average pooling."""
    def __init__(self):
        super().__init__()
        self.fc_maxpool = nn.AdaptiveAvgPool2d((1, 1))


class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 16),
            conv_block(16, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256)
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)

        return self.classifier(x)


# Vsi modeli, ki jih lahko izberemo z `python -m scripts.run --model <ime>`.
# Nove arhitekture dodaj kot nov razred in nov vnos tukaj; starih ne brisi,
# sicer njihovih shranjenih utezi ni vec mogoce nalozit.
MODELS = {
    "ResNet_untrained": ResnetUntrained,
    "ResNet_pretrained": ResnetPretrained,
    "ResNet_avgpool": Resnet_AvgPool,
    "custom": CustomCNN
}


def build_model(name):
    """Ustvari (nenaucen) model po imenu iz MODELS."""
    if name not in MODELS:
        raise ValueError(f"Neznan model '{name}'. Na voljo: {', '.join(MODELS)}")
    return MODELS[name]()


def load_trained_model(model_folder, device):
    """Nalozi nauceni model iz mape runa: arhitekturo prebere iz config.json, utezi iz trained_model_weights.pth.

    Za stare rune brez config.json (ali s starim imenom 'baseline') uporabi ResNet_pretrained,
    ki ima enako zgradbo, zato se utezi nalozijo pravilno.
    """
    config_path = os.path.join(model_folder, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            model_name = json.load(f)["model"]
    else:
        model_name = "ResNet_pretrained"
    if model_name == "baseline":
        model_name = "ResNet_pretrained"

    model = build_model(model_name)
    model.to(device)
    model.load_state_dict(torch.load(os.path.join(model_folder, "trained_model_weights.pth"), map_location=device))
    model.eval()
    return model
