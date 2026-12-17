import math

def cosine_annealing_schedule(base_lr: float, min_lr: float, total_steps: int, current_step: int) -> float:
    
    # 1. Half of the learning rate span
    half_span = 0.5 * (base_lr - min_lr)

    scaled = half_span * (1.0 + math.cos(math.pi * current_step / total_steps))

    return min_lr + scaled
