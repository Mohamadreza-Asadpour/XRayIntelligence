"""DenseNet-121 classifier - a standard baseline in chest X-ray literature."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models

from app.models.architectures.base import MedVisionModel, _create_classifier_head


class DenseNet121Classifier(MedVisionModel):
    """DenseNet-121 (torchvision) with a configurable classification head."""

    architecture = "densenet121"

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
        in_features = int(self._backbone.classifier.in_features)  # type: ignore[arg-type,union-attr]
        self._backbone.classifier = nn.Identity()
        self._head = _create_classifier_head(in_features, num_classes, dropout, head_hidden_dim)
        if freeze_backbone:
            for param in self._backbone.parameters():
                param.requires_grad_(False)

    def _build_backbone(self, pretrained: bool) -> nn.Module:
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        return models.densenet121(weights=weights)

    @property
    def backbone(self) -> nn.Module:
        return self._backbone

    @property
    def head(self) -> nn.Module:
        return self._head

    @property
    def gradcam_target_layer_names(self) -> list[str]:
        return ["backbone.features.denseblock4"]
