import torch
from torch import nn

from util.midas_loss import GradientLoss, reduction_batch_based, reduction_image_based


# class SiLogLoss(nn.Module):
#     """Scale-Invariant Log loss (Eigen 2014). Mantenuta per riprodurre il codice
#     ufficiale MAFENet. Con shift +1 per gestire altezze 0 (suolo) in nDSM."""

#     def __init__(self, lambd=0.5):
#         super().__init__()
#         self.lambd = lambd

#     def forward(self, pred, target, valid_mask):
#         valid_mask = valid_mask.detach()
#         if valid_mask.sum() == 0:
#             return torch.tensor(0.0, device=pred.device)

#         pred_log = torch.log(torch.clamp(pred[valid_mask], min=1e-4) + 1.0)
#         target_log = torch.log(target[valid_mask] + 1.0)

#         diff_log = target_log - pred_log

#         loss = torch.sqrt(torch.pow(diff_log, 2).mean() -
#                           self.lambd * torch.pow(diff_log.mean(), 2))

#         return loss

# class SiLogLoss(nn.Module):
#     def __init__(self, lambd=0.5):
#         super().__init__()
#         self.lambd = lambd

#     def forward(self, pred, target, valid_mask):
#         valid_mask = valid_mask.detach()
#         diff_log = torch.log(target[valid_mask]) - torch.log(pred[valid_mask])
#         #diff_log = target[valid_mask] - pred[valid_mask]
#         loss = torch.sqrt(torch.pow(diff_log, 2).mean() -
#                           self.lambd * torch.pow(diff_log.mean(), 2))

#         return loss

class SiLogLoss(nn.Module):
    def __init__(self, lambd=0.5):
        super().__init__()
        self.lambd = lambd

    def forward(self, pred, target, valid_mask):
        valid_mask = valid_mask.detach()
        
        # Se non ci sono pixel validi, ritorna 0
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device)

        # 1. PROTEZIONE PRED: Evita il log(0) limitando il minimo a 1e-6 (un millimetro)
        p = torch.clamp(pred[valid_mask], min=1e-6)
        
        # Il target è già protetto dal min_depth = 0.001
        t = target[valid_mask]

        diff_log = torch.log(t) - torch.log(p)
        
        # Calcolo della varianza
        variance = torch.pow(diff_log, 2).mean() - self.lambd * torch.pow(diff_log.mean(), 2)
        
        # 2. PROTEZIONE RADICE: A causa dell'imprecisione dei float32 di PyTorch, 
        # la varianza potrebbe diventare tipo -0.00000001. La radice quadrata 
        # di un numero negativo dà NaN. Clampiamo a 1e-6.
        loss = torch.sqrt(torch.clamp(variance, min=1e-6))

        return loss


class MaskedL1Loss(nn.Module):
    """L1 mascherata, batch-based reduction (consistente con GradientLoss di MiDaS).
    Allineata alle metriche MAE/RMSE riportate dal paper."""

    def __init__(self, reduction='batch-based'):
        super().__init__()
        self._reduction = reduction_batch_based if reduction == 'batch-based' else reduction_image_based

    def forward(self, pred, target, valid_mask):
        valid_mask = valid_mask.detach().float()
        diff = torch.abs(pred - target) * valid_mask
        per_sample = torch.sum(diff, dim=(1, 2))
        M = torch.sum(valid_mask, dim=(1, 2))
        return self._reduction(per_sample, M)


class L1GradientLoss(nn.Module):
    """L = L1(pred, gt) + grad_weight * GradientLoss_multi-scala(pred, gt).

    Loss standard in letteratura DSM/height-estimation (DSMNet, IM2ELEVATION,
    IMG2HEIGHT). Ottimizza direttamente l'errore assoluto in metri (allineato a
    MAE/RMSE) e penalizza la differenza di gradiente su 4 scale per preservare
    i contorni degli edifici (utile per la metrica B10)."""

    def __init__(self, grad_weight=0.25, scales=4, reduction='batch-based'):
        super().__init__()
        self.grad_weight = grad_weight
        self.l1 = MaskedL1Loss(reduction=reduction)
        self.grad = GradientLoss(scales=scales, reduction=reduction)

    def forward(self, pred, target, valid_mask):
        valid_mask = valid_mask.detach().float()
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device)
        return self.l1(pred, target, valid_mask) + self.grad_weight * self.grad(pred, target, valid_mask)

class StableSiLogLoss(nn.Module):
    def __init__(self, lambd=0.5, alpha=1.0):
        super().__init__()
        self.lambd = lambd
        self.alpha = alpha # Offset per evitare log(0) e gestire il suolo nDSM

    def forward(self, pred, target, valid_mask):
        valid_mask = valid_mask.detach()
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)

        # Applichiamo alpha per shiftare tutto > 0
        p = pred[valid_mask] + self.alpha
        t = target[valid_mask] + self.alpha

        diff_log = torch.log(t) - torch.log(p)
        
        variance = torch.pow(diff_log, 2).mean() - self.lambd * torch.pow(diff_log.mean(), 2)
        
        # Epsilon (1e-6) dentro la radice per evitare NaN su differenze millimetriche
        loss = torch.sqrt(variance + 1e-6)
        return loss

class MetricDSMLoss(nn.Module):
    def __init__(self, silog_weight=1.0, l1_weight=0.1):
        super().__init__()
        self.silog = StableSiLogLoss(lambd=0.5, alpha=1.0)
        self.silog_weight = silog_weight  # <-- Aggiunto questo
        self.l1_weight = l1_weight

    def forward(self, pred, target, valid_mask):
        valid_mask = valid_mask.detach().float()
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        
        pred_safe = torch.clamp(pred, min=0.0)
        silog_loss = self.silog(pred_safe, target, valid_mask.bool())
        
        # Aggiungiamo un leggero termine L1 per ancorare la scala assoluta in metri
        l1_loss = torch.abs(pred - target) * valid_mask
        l1_loss = l1_loss.sum() / valid_mask.sum()
        
        # <-- Corretto l'uso di self.silog_weight
        return silog_loss * self.silog_weight + l1_loss * self.l1_weight