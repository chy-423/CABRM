import torch
from models.resnet import *
from models.resnet_bcl import *

def get_model(args, num_class_list):

    if args.loss_fn in ['cabrm']:
        model = bcl_model(args.num_class, use_norm=args.use_norm).cuda()
        print('    Total params: %.2fM' % (sum(p.numel() for p in model.parameters())/1000000.0))
    else:
        model = resnet32(args.num_class, use_norm= args.use_norm).cuda()
        print('    Total params: %.2fM' % (sum(p.numel() for p in model.parameters())/1000000.0))
        
    torch.backends.cudnn.benchmark = True
    return model

        