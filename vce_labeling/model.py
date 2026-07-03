import logging

import timm
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class MobileNetV3Small(nn.Module):
    """MobileNetV3-Small 0.75 via timm for VCE image classification."""

    def __init__(self, labels: int, pretrained: bool = False,
                 drop_rate: float = 0.3, drop_path_rate: float = 0.2, **kwargs):
        super().__init__()
        self.backbone = timm.create_model(
            "mobilenetv3_small_075",
            pretrained=pretrained,
            num_classes=labels,
            drop_rate=drop_rate,
            drop_path_rate=drop_path_rate,
        )
        logger.info("MobileNetV3Small 0.75: %d classes, pretrained=%s, "
                    "drop_rate=%s, drop_path_rate=%s",
                    labels, pretrained, drop_rate, drop_path_rate)

    @property
    def name(self) -> str:
        return "mobilenet_v3_small"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the 1024-d pre-logits vector (the classifier's input).

        This is the head-expanded embedding (``conv_head`` output), not the
        432-d pooled conv-block feature map — see the note in save_latent_vectors.
        """
        return self.backbone.forward_head(
            self.backbone.forward_features(x), pre_logits=True
        )
