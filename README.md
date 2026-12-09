# CABRM

This repository is the official implementation of our paper *Confusion-Aware Balanced Risk Minimization for Long-Tailed Recognition*, presented at the AAAI Conference on Artificial Intelligence (AAAI-27).

## Confusion-Aware Balanced Risk Minimization for Long-Tailed  Recognition

Existing long-tailed recognition methods primarily mitigate head-class dominance through resampling, loss reweighting, or logit adjustment. While effective in correcting class-prior imbalance, they rarely account for the nonuniform confusion among classes. From a balanced-risk perspective, scarce supervision makes tail classes particularly vulnerable to representation entanglement and prediction bias toward head or semantically similar classes, resulting in disproportionately high confusion-induced risk. To address this issue, we propose a confusion-aware balanced risk minimization framework that targets two complementary sources of confusion-induced risk. At the feature level, a prototype-based confusion matrix identifies class pairs with substantial representation overlap and adaptively modulates their temperatures in balanced contrastive learning. By imposing stronger separation on highly confused classes, this mechanism reduces representation ambiguity and the associated class-conditional risk. At the decision level, a soft class-confusion matrix captures asymmetric error transitions and dynamically adjusts logits to suppress high-risk misclassifications, particularly those from tail to head classes. The two mechanisms jointly reduce confusion-induced errors and balance class-conditional risks, thereby learning more reliable decision rules beyond conventional frequency-based compensation. Extensive experiments on CIFAR-LT, ImageNet-LT, and iNaturalist2018 demonstrate consistent improvements over strong baselines. Further analyses show that our method reduces both feature- and decision-level confusion, narrows the risk disparity between head and tail classes, and yields more balanced decision boundaries.

## Requirements
 - pytorch
 - torchvision
 - progress
```shell 
pip install torch torchvision progress
```

## Running Examples

```shell 
python main.py --gpu 0 --dataset cifar100 --name CAFAR100_IR100_cabrm --loss_fn cabrm --imb_ratio 100 --use_norm --cos --cutout --aug_type autoaug_cifar --wd 5e-4 --lr_decay 0.1 --lr 0.15 --epochs 400

python main.py --gpu 0 --dataset cifar100 --name CAFAR100_IR50_cabrm --loss_fn cabrm --imb_ratio 50 --use_norm --cos --cutout --aug_type autoaug_cifar --wd 5e-4 --lr_decay 0.1 --lr 0.15 --epochs 400

python main.py --gpu 0 --dataset cifar10 --name CAFAR10_IR100_cabrm --loss_fn cabrm --imb_ratio 100 --use_norm --cos --cutout --aug_type autoaug_cifar --wd 5e-4 --lr_decay 0.1 --lr 0.15 --epochs 400

python main.py --gpu 0 --dataset cifar10 --name CAFAR10_IR50_cabrm --loss_fn cabrm --imb_ratio 50 --use_norm --cos --cutout --aug_type autoaug_cifar --wd 5e-4 --lr_decay 0.1 --lr 0.15 --epochs 400
```

## References

https://github.com/sumyeongahn/CUDA_LTR/

https://github.com/FlamieZhu/Balanced-Contrastive-Learning

https://github.com/quotation2520/dbm_ltr
