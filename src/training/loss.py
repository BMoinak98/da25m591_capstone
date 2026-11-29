import torch
import torch.nn as nn
import torch.nn.functional as F


class SymmetricContrastiveLoss(nn.Module):
    """Symmetric InfoNCE loss for aligning query text embeddings and region image embeddings."""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, text_embeds: torch.Tensor, image_embeds: torch.Tensor) -> torch.Tensor:
        text_embeds = F.normalize(text_embeds, p=2, dim=-1)
        image_embeds = F.normalize(image_embeds, p=2, dim=-1)

        logits = torch.matmul(text_embeds, image_embeds.T) / self.temperature
        labels = torch.arange(logits.size(0), device=logits.device)

        loss_t2i = F.cross_entropy(logits, labels)
        loss_i2t = F.cross_entropy(logits.T, labels)
        return 0.5 * (loss_t2i + loss_i2t)


class CrossEncoderRankingLoss(nn.Module):
    """Binary cross-entropy loss over relevance logits for hard-negative reranker training."""

    def __init__(self, pos_weight: float = 2.0):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        weight = torch.tensor([self.pos_weight], device=logits.device, dtype=logits.dtype)
        return F.binary_cross_entropy_with_logits(logits.view(-1), labels.float().view(-1), pos_weight=weight)