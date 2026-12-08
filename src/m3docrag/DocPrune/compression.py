import torch.nn.functional as F
import torch
import math

def pruning(x, mask, dim=1, group_num=1, device="cuda"):
    if x is None:
        return x

    mask = mask.view(-1)
    base_idx = (mask.nonzero(as_tuple=False) * group_num)
    offsets  = torch.arange(group_num, device=device)
    keep_idx = (base_idx + offsets).reshape(-1)

    return x.index_select(dim, keep_idx) if type(x) != tuple \
            else tuple([t.index_select(dim, keep_idx) for t in x])


def BTP(pixel_values, grayscale, tau_e, tau_bg, group_num = 1, device = "cuda"):
    p_h, p_w = 14, 14
    B, C, H, W = pixel_values.shape
    pixel_values = pixel_values.to(torch.float32)
    merge_size = int(math.sqrt(group_num))
    h, w = (H // merge_size) // p_h, (W // merge_size) // p_w

    # 1. Convert RGB to grayscale
    if grayscale == 0:  # (1, 3, 448, 448)
        gray_pixel = pixel_values.mean(dim=1)
    elif grayscale == 1:
        gray_pixel = (pixel_values * torch.tensor([0.299, 0.587, 0.114], device=device).view(1, 3, 1, 1)).sum(dim=1)
    else:
        raise ValueError
    # (1, 448, 448) > (1, 32, 1, 14, 32, 1, 14) > (1, 32, 32, 1, 1, 14, 14) > (1024, 196)
    patch_values = gray_pixel.reshape(-1, h, merge_size, p_h, w, merge_size, p_w).permute(0, 1, 4, 2, 5, 3, 6).reshape(-1, p_h * p_w)

    # 2. Get the background mode pixel
    values, counts = torch.unique(patch_values, return_counts=True)
    mode_pixel = values[counts.argmax()].item()

    # 3. create foreground Mask
    T_P = patch_values.shape[-1]
    bg_pixel = ((patch_values - mode_pixel).abs() <= tau_e)  # (1024(T), 196(P))
    bg_ratio = bg_pixel.sum(dim=-1) / T_P  # (1024(T))
    content_mask = bg_ratio < tau_bg

    # 4. transform mask based group_num/merge_size
    content_mask = content_mask.reshape(-1, group_num).sum(dim=-1) != 0
    content_mask = content_mask.reshape(-1)

    return content_mask

def QTP(doc_sim, H, W, group_num = 1, kernel_size = [45, 45], tau_qst = 0.01, device="cuda"):
    merge_size = int(math.sqrt(group_num))
    h, w = (H // merge_size), (W // merge_size)

    # 1. Interpolate from Ret to QA
    doc_sim = (torch.stack(doc_sim).to(device=device).reshape(-1, 1, 32, 32) + 1) / 2
    x = F.interpolate(doc_sim, size=(h, w), mode='bilinear', align_corners=False)

    # 2. Smoothing
    kernel_size_y, kernel_size_x = kernel_size
    py, px = kernel_size_y // 2, kernel_size_x // 2
    G = _gaussian_kernel2d(kernel_size_y, kernel_size_x, device=device).view(1, 1, kernel_size_y, kernel_size_x)
    x = F.pad(x, (px, px, py, py), mode="reflect")
    x = F.conv2d(x, G)

    # 3. Normalization & Mask
    x = (x - x.min()) / (x.max() - x.min())
    question_relevant_mask  = x > tau_qst

    return question_relevant_mask.reshape(-1)

def _gaussian_kernel2d(ky: int, kx: int, base_truncate: float = 3.0,
                       dtype=torch.float32, device=None) -> torch.Tensor:
    ry, rx = (ky - 1) // 2, (kx - 1) // 2
    sig_y = max(ry / max(base_truncate, 1e-6), 1e-6)
    sig_x = max(rx / max(base_truncate, 1e-6), 1e-6)

    y = torch.arange(-ry, ry + 1, dtype=dtype, device=device)
    x = torch.arange(-rx, rx + 1, dtype=dtype, device=device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    k = torch.exp(-0.5 * ((yy / sig_y) ** 2 + (xx / sig_x) ** 2))
    k = k / k.sum()
    return k

def CTP(hidden_states, tau_comp, tau_att, importance, len_tokens, device="cuda"):
    len_prompt, len_img, len_query = len_tokens
    interpretation = hidden_states[:, -1].norm(dim=-1).item()

    if interpretation > tau_comp:
        # 1. Normalize
        imp_img = importance[:, len_prompt:len_prompt+len_img]
        imp_img = imp_img / imp_img.mean(dim=-1)

        # 2. Mask
        mask_img = (imp_img >= tau_att)
        mask_prompt, mask_query = torch.ones((1, len_prompt), device=device, dtype=torch.bool), torch.ones(1, len_query, device=device, dtype=torch.bool)
        CTP_mask = torch.cat([mask_prompt, mask_img, mask_query], dim=1)

        return CTP_mask, False
    return None, True

def resetInfo(info, info_DocPrune = None):

    info["source"] = None
    info["importance"] = None
    info["source_vis"] = None

    info["CTP"]["activate"] = True
    info["profile_enc"].reset()
    info["profile_dec"].reset()

    if info_DocPrune is not None:
        # [BTP, QTP, CTP]; a falsy entry (e.g. 0) disables that stage.
        cfg_BTP, cfg_QTP, cfg_CTP = info_DocPrune
        if cfg_BTP:
            info["BTP"]["use"]         = True
            info["BTP"]["tau_bg"]         = cfg_BTP[0]
            info["BTP"]["tau_e"]          = cfg_BTP[1]
            info["BTP"]["grayscale_type"] = cfg_BTP[2]

        if cfg_QTP:
            info["QTP"]["use"]  = True
            info["QTP"]["tau_qst"]  = cfg_QTP[0]

        if cfg_CTP:
            info["CTP"]["use"] = True
            info["CTP"]["tau_comp"] = cfg_CTP[0]
            info["CTP"]["tau_att"]  = cfg_CTP[1]
