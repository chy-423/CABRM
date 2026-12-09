import torch
import torch.optim as optim
from losses.CABRM import CABRM
from torch.optim import lr_scheduler
from utils.common import adjust_learning_rate


def get_optimizer(args, model, train_criterion):
    _model = model
    model_params = [p for p in _model.parameters() if p.requires_grad]
    criterion_params = [p for p in train_criterion.parameters() if p.requires_grad]
    params_list = [
        {
            "params": model_params,
            "lr": args.lr,
            "weight_decay": args.wd,
        }
    ]
    if len(criterion_params) > 0:
        params_list.append(
            {
                "params": criterion_params,
                "lr": getattr(args, "criterion_lr", args.lr),
                "weight_decay": 0.0,
            }
        )
    return optim.SGD(
        params_list,
        momentum=args.momentum,
        nesterov=args.nesterov
    )

def get_scheduler(args, optimizer):
    if args.scheduler == 'cosine':
        return lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min = 0)
    elif args.scheduler == 'warmup':
        return None

def get_loss(args, N_SAMPLES_PER_CLASS):
    if args.loss_fn == 'cabrm':
        train_criterion = CABRM(args, N_SAMPLES_PER_CLASS)
    else:
        raise NotImplementedError

    return train_criterion

