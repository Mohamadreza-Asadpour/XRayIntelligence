"""EfficientNet-B0 classifier - the most efficient supported architecture."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

from app.models.architectures.base import MedVisionModel, _create_classifier_head


class EfficientNetB0Classifier(MedVisionModel):
    """EfficientNet-B0 (torchvision) with a configurable classification head."""

    architecture = "efficientnet_b0"

    def __init__(
        self,
        num_classes: int,
        dropout: float = 0.2,
        pretrained: bool = False,
        head_hidden_dim: int | None = None,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__(num_classes=num_classes, dropout=dropout)
        self._backbone = self._build_backbone(pretrained)
        in_features = int(self._backbone.classifier[1].in_features)  # type: ignore[index,union-attr]
        self._backbone.classifier = nn.Identity()
        self._head = _create_classifier_head(in_features, num_classes, dropout, head_hidden_dim)
        if freeze_backbone:
            for param in self._backbone.parameters():
                param.requires_grad_(False)

    def _build_backbone(self, pretrained: bool) -> nn.Module:
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        return models.efficientnet_b0(weights=weights)

    @property
    def backbone(self) -> nn.Module:
        return self._backbone

    @property
    def head(self) -> nn.Module:
        return self._head

    @property
    def gradcam_target_layer_names(self) -> list[str]:
        # Final conv block before average pooling (1280 channels).
        return ["backbone.features.8"]
