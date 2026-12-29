import torch.nn.functional as F
import torch

#def distillation_loss(student_logits, teacher_logits, labels, temperature, alpha):
    #student_logits = student_logits.float()
    #student_log_probs = F.log_softmax(student_logits / temperature, dim=1)
    #teacher_logits = teacher_logits.detach().float()
    #teacher_probs = F.softmax(teacher_logits / temperature, dim=1)
    #kd = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
    #kd_scaled = kd * (temperature ** 2)
    #ce = F.cross_entropy(student_logits, labels)
    #total_loss = alpha * kd_scaled + (1 - alpha) * ce
    #return total_loss, ce, kd_scaled



def _standardize_logits(logits):
    mean = logits.mean(dim=1, keepdim=True)
    std = logits.std(dim=1, keepdim=True)
    return (logits - mean) / (std + 1e-7)


def distillation_loss(
    student_logits,
    teacher_logits,
    labels,
    temperature,
    alpha,
    *,
    standardize_logits=False,
):
    student_logits = student_logits.float()
    teacher_logits = teacher_logits.detach().float()
    ce = F.cross_entropy(student_logits, labels)

    if standardize_logits:
        student_logits = _standardize_logits(student_logits)
        teacher_logits = _standardize_logits(teacher_logits)

    student_log_probs = F.log_softmax(student_logits / temperature, dim=1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=1)

    kd = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean")
    kd_scaled = kd * temperature**2
    total_loss = (1 - alpha) * ce + alpha * kd_scaled

    return total_loss, ce, kd_scaled

