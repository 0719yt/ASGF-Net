"""ResNet18 feature extractor with ImageNet initialization for ASGF-Net."""

from torch import nn
from torch.hub import load_state_dict_from_url
from torchvision.models import ResNet18_Weights, resnet18


def build_encoder(pretrained):
    model = resnet18(weights=None)
    if pretrained:
        state_dict = load_state_dict_from_url(
            ResNet18_Weights.IMAGENET1K_V1.url,
            map_location="cpu", check_hash=True, weights_only=True,
        )
        model.load_state_dict(state_dict)

    # Preserve the Sequential index of the original ResNet18 stem.
    model.maxpool = nn.Identity()
    return nn.Sequential(*list(model.children())[:-2])
