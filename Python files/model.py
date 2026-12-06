#Import model van de TA's

import numpy as np
import torch
from torch import nn
from torchvision import models


class SkinLesionClassifier(nn.Module):
    def __init__(self, pretrained=False, dropout=0.3):
        super().__init__()

        # EfficientNet-B0: klein (~5M parameters) en snel, past bij de kleine beelden (~131 px).
        # pretrained=True: gewichten van ImageNet als startpunt, het model kent dan al randen, kleuren en texturen.
        # Standaard False zodat het model ook zonder internet aangemaakt kan worden (bv. bij de submission,
        # daar laden we toch onze eigen getrainde gewichten uit de checkpoint).
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        n_features = backbone.classifier[1].in_features  # 1280
        backbone.classifier = nn.Identity()
        self.backbone = backbone

        # 1 output per beeld: de logit voor "maligne"
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_features, 1))

    def forward(self, images):
        """Return raw logits.

        Args:
            images: float tensor with shape [B, 3, H, W].

        Returns:
            Float tensor with shape [B], including when B equals 1.
        """
        features = self.backbone(images)
        # squeeze(1) en niet squeeze(): bij B=1 blijft de vorm dan [1] i.p.v. []
        # Geen sigmoid hier, BCEWithLogitsLoss doet dat zelf (numeriek stabieler)
        return self.head(features).squeeze(1)


@torch.no_grad()
def predict(model, loader, device):
  """Generate predictions.

  Returns:
      A tuple (isic_ids, probabilities) containing aligned lists.
      Each probability must be a finite number in [0, 1].
  """
  model.eval()
  isic_ids, probabilities = [], []
  for batch in loader:
      logits = model(batch["image"].to(device))
      probs = torch.sigmoid(logits.float()).cpu().numpy()
      isic_ids += list(batch["isic_id"])
      probabilities += probs.tolist()

  # zekerheid: geen NaN/inf en altijd binnen [0, 1]
  probabilities = np.clip(np.nan_to_num(probabilities, nan=0.0), 0.0, 1.0).tolist()
  return isic_ids, probabilities
