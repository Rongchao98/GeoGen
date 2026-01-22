import torch
import torch.nn.functional as F

def gather(consts: torch.Tensor, t: torch.Tensor):
    """Gather consts for $t$ and reshape to feature map shape"""
    c = consts.gather(-1, t)
    return c.reshape(-1, 1, 1)

# Get the noised images (xt) and the noise (our target)
def q_xt_x0(x0, t, alpha_bar):
    mean = gather(alpha_bar, t)**0.5 * x0
    var = 1 - gather(alpha_bar, t)
    eps = torch.randn_like(x0).to(x0.device)
    return mean + (var**0.5) * eps, eps  # also returns noise

def compute_alpha(beta, t):
    beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
    a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1)
    return a

def p_xt_from_noise(xt, noise, t, next_t, beta, device, eta=0):
    at = compute_alpha(beta.to(device), t.long())
    at_next = compute_alpha(beta, next_t.long())
    x0_t = (xt - noise * (1 - at).sqrt()) / at.sqrt()
    c1 = (eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt())
    c2 = ((1 - at_next) - c1 ** 2).sqrt()
    eps = torch.randn(xt.shape, device=xt.device)
    xt_next = at_next.sqrt() * x0_t + c1 * eps + c2 * noise
    return xt_next

def p_xt_from_x0(xt, pred_x0, t, next_t, beta, device, eta=0):
    at = compute_alpha(beta.to(device), t.long())
    at_next = compute_alpha(beta, next_t.long())
    pred_noise = (xt - at.sqrt() * pred_x0) / (1 - at).sqrt()
    c1 = (eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt())
    c2 = ((1 - at_next) - c1 ** 2).sqrt()
    eps = torch.randn(xt.shape, device=xt.device)
    xt_next = at_next.sqrt() * pred_x0 + c1 * eps + c2 * pred_noise
    return xt_next

