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
    # 4. 计算MAE和RMSE（包含无效区域的0值）
    diff = pred_masked - target_masked
    mae = torch.mean(torch.abs(diff))
    rmse = torch.sqrt(torch.mean(diff ** 2))

    return {'s1': s1.item(), 'MAE': mae.item(), 'rmse': rmse.item()}