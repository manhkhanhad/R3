import math
import random
import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR

def set_seed(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device(args):
    return torch.device(args.device) if torch.cuda.is_available() else torch.device("cpu")

def initial_optimizer_scheduler(
    model, 
    lr, 
    wd, 
    optimizer, 
    epochs,  
    batchnum_per_epoch, 
    scheduler_type,
    warmup_ratio=None,
    warmup_step=None
):
    # optimizer 
    if optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=wd
        )
    else:
        raise ValueError("Invalid optimizer.")
    
    # scheduler
    total_steps = epochs * batchnum_per_epoch
    if warmup_ratio is not None:
        warmup_steps = int(total_steps * warmup_ratio)
    elif warmup_step is not None:
        warmup_steps = warmup_step
    else:
        warmup_steps = 0

    def lr_lambda_cos(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        else:
            progress = float(current_step - warmup_steps) / float(
                max(1, total_steps - warmup_steps)
            )
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    
    def lr_lambda_linear(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        else:
            return max(0.0, float(total_steps - current_step) / float(max(1, total_steps - warmup_steps)))

    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lr_lambda_cos if scheduler_type == "cosine" else lr_lambda_linear
    ) if scheduler_type != "none" else None

    return optimizer, scheduler
