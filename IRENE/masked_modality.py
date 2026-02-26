import torch
import torch.nn as nn


class IRENE_MaskedModality(nn.Module):
    """Generate modality masks for image/text streams.

    Produces broadcastable masks with shape [B, 1, d_model] where values are 0 or 1.
    """

    def __init__(self, d_model=768):
        super().__init__()
        # Lightweight learnable scales to keep this module trainable if desired.
        self.image_scale = nn.Parameter(torch.ones(1, 1, d_model))
        self.text_scale = nn.Parameter(torch.ones(1, 1, d_model))

    def apply_modality_masking(self, x_i, x_t, mask_prob=0.3):
        if not (0.0 <= mask_prob <= 1.0):
            raise ValueError(f"mask_prob must be in [0, 1], got {mask_prob}")

        bsz = x_i.size(0)
        device = x_i.device

        keep_i = (torch.rand(bsz, 1, 1, device=device) > mask_prob).float()
        keep_t = (torch.rand(bsz, 1, 1, device=device) > mask_prob).float()

        mask_i = keep_i * self.image_scale
        mask_t = keep_t * self.text_scale

        return x_i * mask_i, x_t * mask_t, mask_i, mask_t
