import torch


def eval_depth(pred, target, valid_mask):
    assert pred.shape == target.shape

    pred_masked = pred.clone()
    target_masked = target.clone()
    pred_masked[~valid_mask] = 0.0
    target_masked[~valid_mask] = 0.0

    # 2. 处理除零问题：添加微小值避免无穷大
    eps = 1e-6
    valid_pred = pred[valid_mask] + eps
    valid_target = target[valid_mask] + eps

    # 3. 计算阈值指标（s1）
    if len(valid_pred) > 0:
        thresh = torch.max(valid_target / valid_pred, valid_pred / valid_target)
        s1 = torch.sum(thresh < 1.1).float() / len(thresh)
        delta1 = torch.sum(thresh < 1.25).float() / len(thresh)
    # 4. 计算MAE和RMSE（包含无效区域的0值） -> calcola mae e rmse su tutta l'immagine, includendo i valori 0 nelle aree non valide
    diff = pred_masked - target_masked
    # diff = valid_pred - valid_target
    mae = torch.mean(torch.abs(diff))
    rmse = torch.sqrt(torch.mean(diff ** 2))

    return {'s1': s1.item(), 'delta1': delta1.item(), 'MAE': mae.item(), 'rmse': rmse.item()}

# def eval_depth(pred, target):
#     """
#     Calcola le metriche solo sui pixel validi estratti tramite maschera.
#     pred e target qui sono già vettori 1D (già filtrati dalla maschera).
#     """
#     if pred.numel() == 0:
#         return {'s1': 0.0, 'MAE': 0.0, 'rmse': 0.0, 'b10': 0.0}

#     # 1. Calcolo metriche di soglia (Rapporti)
#     eps = 1e-6
#     #thresh = torch.max((target + eps) / (pred + eps), (pred + eps) / (target + eps))
#     # Metodo più sicuro per evitare divisioni per zero
#     thresh = torch.max(pred / (target + eps), target / (pred + eps))

#     # s1 (Delta 1) standard del paper (Soglia 1.25) -> Target: 0.863
#     s1 = (thresh < 1.25).float().mean()
    
#     # B10 (Building accuracy 10%) introdotta dal paper (Soglia 1.1) -> Target: 0.554
#     b10 = (thresh < 1.1).float().mean()

#     # 2. Calcolo errori lineari (MAE e RMSE)
#     diff = pred - target
#     mae = torch.abs(diff).mean()
#     rmse = torch.sqrt((diff ** 2).mean())

#     return {
#         's1': s1.item(), 
#         'MAE': mae.item(), 
#         'rmse': rmse.item(),
#         'b10': b10.item() # Opzionale, se vuoi monitorare la metrica difficile del paper
#     }

# def eval_depth(pred, target, valid_mask):
#     # Assicuriamoci che siano float e abbiano la stessa forma
#     assert pred.shape == target.shape
    
#     # 1. Estraiamo solo i pixel validi (vettori 1D)
#     # Questo risolve alla radice il problema delle medie errate
#     valid_pred = pred[valid_mask]
#     valid_target = target[valid_mask]

#     # Gestione caso limite: nessun pixel valido nell'immagine
#     if valid_pred.numel() == 0:
#         return {'s1': 0.0, 'delta1': 0.0, 'MAE': 0.0, 'RMSE': 0.0}

#     # 2. Evitiamo divisioni per zero per le metriche relative
#     # Nota: la profondità target non dovrebbe essere mai <= 0 se il mask è corretto
#     eps = 1e-6
    
#     # 3. Calcolo Soglie (Threshold metrics)
#     # Calcoliamo il rapporto massimo tra predetto e reale
#     thresh = torch.max(valid_target / (valid_pred + eps), valid_pred / (valid_target + eps))
    
#     s1 = (thresh < 1.10).float().mean()
#     delta1 = (thresh < 1.25).float().mean()

#     # 4. Calcolo MAE e RMSE (Solo sui pixel validi)
#     diff = valid_pred - valid_target
#     abs_diff = torch.abs(diff)
    
#     mae = abs_diff.mean()
#     rmse = torch.sqrt((diff ** 2).mean())

#     return {
#         's1': s1.item(), 
#         'delta1': delta1.item(), 
#         'MAE': mae.item(), 
#         'rmse': rmse.item()
#     }