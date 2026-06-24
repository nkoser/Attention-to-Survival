from torch import nn

from models.dctm import get_model


class TextDCTM(nn.Module):
    def __init__(self, dctm_config: dict
                 ):
        super().__init__()
        # Initialize embeddings and other parameters here

        self.model = nn.Sequential(
            nn.Linear(8, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
        )

        self.head = get_model(**dctm_config)

    def forward(self, batch_comb, time):  # [B, N_vis, d]

        out = self.model(batch_comb)
        out = self.head(out, time)
        return out

    def forward_loss(self,
                     batch_comb,
                     time=None,
                     event=None):  # [B, N_vis, d]
        out = self.model(batch_comb)
        loss = self.head.nllloss(out, time, event)
        return loss
