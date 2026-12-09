from __future__ import print_function
import torch
import torch.nn as nn
import torch.nn.functional as F

class BalSCL(nn.Module):
    def __init__(self, cls_num_list=None, temperature=0.1):
        super(BalSCL, self).__init__()
        self.temperature = temperature
        self.cls_num_list = cls_num_list

    def _get_gamma(self, epoch, start=5, end=10):
        if epoch < start:
            return 0.0
        elif start <= epoch < end:
            return (epoch - start) / (end - start)
        else:
            return 1.0

    def forward(self, centers1, features, targets, epoch=None):
        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        batch_size = features.shape[0]
        targets = targets.contiguous().view(-1, 1)
        targets_centers = torch.arange(len(self.cls_num_list), device=device).view(-1, 1)
        targets = torch.cat([targets.repeat(2, 1), targets_centers], dim=0)
        batch_cls_count = torch.eye(len(self.cls_num_list),
                                    device=targets.device)[targets].sum(dim=0).squeeze()
        mask = torch.eq(targets[:2 * batch_size], targets.T).float().to(device)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * 2).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # class-complement
        features = torch.cat(torch.unbind(features, dim=1), dim=0)

        features = torch.cat([features, centers1], dim=0)
        logits_raw = features[:2 * batch_size].mm(features.T)

        gamma = self._get_gamma(epoch)
        if gamma>0:
            with torch.no_grad():

                anchor_features_norm = features[:2 * batch_size]
                centers_norm = centers1

                sim_to_centers = torch.matmul(anchor_features_norm, centers_norm.T)

                feat_probs = F.softmax(sim_to_centers / self.temperature, dim=1)

                anchor_targets = targets[:2 * batch_size]
                target_probs = feat_probs.gather(1, anchor_targets).squeeze(1)

                confusion_score = 1.0 - target_probs
                mean_confusion = confusion_score.mean()
                T_anchor=self.temperature*(1+gamma*(mean_confusion-confusion_score))
                T_anchor = torch.clamp(T_anchor, min=0.05, max=0.15).view(-1, 1).to(logits_raw.dtype)
        else:
            T_anchor = self.temperature

        logits = logits_raw / T_anchor

        # For numerical stability
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()

        # class-averaging
        exp_logits = torch.exp(logits) * logits_mask

        weights_expanded = batch_cls_count[targets.squeeze()].view(1, -1).expand(
            2 * batch_size, 2 * batch_size + len(self.cls_num_list)
        )
        per_ins_weight = weights_expanded - mask
        exp_logits_sum = exp_logits.div(per_ins_weight).sum(dim=1, keepdim=True)

        log_prob = logits - torch.log(exp_logits_sum)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

        loss = - mean_log_prob_pos
        loss = loss.view(2, batch_size).mean()
        return loss

class LogitAdjust(nn.Module):

    def __init__(self, args,cls_num_list, tau=1, weight=None):
        super(LogitAdjust, self).__init__()
        cls_num_list = torch.cuda.FloatTensor(cls_num_list)
        cls_p_list = cls_num_list / cls_num_list.sum()
        m_list = tau * torch.log(cls_p_list)
        self.m_list = m_list.view(1, -1)
        self.weight = weight
        self.cos_scale = args.cos_scale
        self.use_norm = args.use_norm
        self.num_classes = len(cls_num_list)

        self.register_buffer('M', torch.zeros(self.num_classes, self.num_classes))

        self.register_buffer('prob_sums', torch.zeros(self.num_classes, self.num_classes))
        self.register_buffer('class_counts', torch.zeros(self.num_classes))

    def _get_gamma(self, epoch, start=5, end=10):
        if epoch < start:
            return 0.0
        elif start <= epoch < end:
            return (epoch - start) / (end - start)
        else:
            return 1.0

    @torch.no_grad()
    def update_epoch_stats(self):

        counts = self.class_counts.unsqueeze(1).clamp(min=1e-8)
        M_current = self.prob_sums / counts

        self.M.copy_(M_current)

        self.prob_sums.zero_()
        self.class_counts.zero_()

    def forward(self, logits, target,epoch=None):

        q_x = (logits+1)/2

        if self.use_norm:
            x = logits*self.cos_scale
        else:
            x = logits

        if self.training:
            with torch.no_grad():
                probs = F.softmax(x, dim=1)
                self.prob_sums.index_add_(0, target, probs)
                ones = torch.ones_like(target, dtype=self.class_counts.dtype)
                self.class_counts.index_add_(0, target, ones)
        gamma = self._get_gamma(epoch)

        if gamma > 0:
            M_no_diag = self.M.clone()
            M_no_diag.diagonal().fill_(-float('inf'))
            E = torch.exp(M_no_diag)  # shape: [C, C]
            sum_term = torch.matmul(q_x, E.t())
            # sum_term = torch.clamp(sum_term, min=1e-8)
            M_kk = self.M.diagonal().view(1, -1)  # shape: [1, C]

            exp_Mkk = torch.exp(M_kk)
            numerator = exp_Mkk + sum_term
            numerator = torch.clamp(numerator, min=1e-8)

            A_k_sample = torch.log(numerator) - M_kk  # shape: [Batch, C]
            A_hat = gamma * A_k_sample
        else:
            A_hat = 0.0

        x_m = x + self.m_list-A_hat
        return F.cross_entropy(x_m, target, weight=self.weight)

class CABRM(nn.Module):
    def __init__(self, args, cls_num_list, tau=1, weight=None, temperature=0.1):
        super(CABRM, self).__init__()
        self.temperature = temperature
        self.criterion_ce = LogitAdjust(args,cls_num_list).cuda()
        cls_num_list = torch.cuda.FloatTensor(cls_num_list)
        self.criterion_scl = BalSCL(cls_num_list, temperature).cuda()

        self.log_vars = nn.Parameter(torch.zeros(2))

    def forward(self, centers, logits, features, targets, epoch):

        ce_loss = self.criterion_ce(logits, targets,epoch)

        scl_loss = self.criterion_scl(centers, features, targets,epoch)

        precision_ce = torch.exp(-self.log_vars[0])
        loss_ce_adaptive = precision_ce * ce_loss + self.log_vars[0]

        precision_GR = torch.exp(-self.log_vars[1])
        loss_GR_adaptive = precision_GR * scl_loss +self.log_vars[1]

        loss = loss_ce_adaptive + loss_GR_adaptive
        return loss


