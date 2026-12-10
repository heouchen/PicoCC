import math


def epoch_lr(peak, minimum, epoch, epochs, warmup):
    if not 0 <= epoch < epochs or not 0 < warmup < epochs - 1:
        raise ValueError("Invalid learning-rate schedule position")
    if epoch < warmup:
        return peak * (epoch + 1) / warmup
    phase = (epoch - warmup) / (epochs - warmup - 1)
    return minimum + 0.5 * (peak - minimum) * (1 + math.cos(math.pi * phase))
