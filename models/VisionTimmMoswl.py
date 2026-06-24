import timm
import torch
from torch import nn

from models.dctm import get_model


class VisionTimmTransformer(nn.Module):
    def __init__(self, dctm_config: dict = None):
        super().__init__()
        self.dctm_config = dctm_config
        self.vit = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=0)  # returns features
        self.vit_dim = self.vit.num_features
        # self.mlp_head = nn.Sequential(
        #    nn.Linear(self.vit_dim, 1),
        # )
        self.head = get_model(**self.dctm_config)

    def forward(self, images: torch.Tensor, time) -> torch.Tensor:
        """
        images: [B, 3, H, W]
        returns: [B, 1]
        """
        x = self.vit(images)
        x = self.head(x, time)
        return x

    def forward_loss(self, x,
                     time=None,
                     event=None):
        x = self.vit(x)  # [B, N_vis, d]

        loss = self.head.nllloss(x, time, event)
        return loss


if __name__ == "__main__":
    model = VisionTimmTransformer()
    dummy_img = torch.randn(2, 3, 224, 224)
    out = model(dummy_img)
    print(out.shape)  # should be [2, 1]
