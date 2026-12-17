import torch
import math
eps = 1e-10

#Cross-correlation matrix
def cross_correlation(H_fuse, H_ref):
    N_spectral = H_fuse.shape[1]

    # Rehsaping fused and reference data
    H_fuse_reshaped = H_fuse.view(N_spectral, -1)
    H_ref_reshaped = H_ref.view(N_spectral, -1)

    # Calculating mean value
    mean_fuse = torch.mean(H_fuse_reshaped, 1).unsqueeze(1)
    mean_ref = torch.mean(H_ref_reshaped, 1).unsqueeze(1)

    CC = torch.sum((H_fuse_reshaped- mean_fuse)*(H_ref_reshaped-mean_ref), 1)/torch.sqrt(torch.sum((H_fuse_reshaped- mean_fuse)**2, 1)*torch.sum((H_ref_reshaped-mean_ref)**2, 1))

    CC = torch.mean(CC)
    return CC

# Spectral-Angle-Mapper (SAM)
def SAM(H_fuse, H_ref):
    #Compute number of spectral bands
    N_spectral = H_fuse.shape[1]

    # Rehsaping fused and reference data
    H_fuse_reshaped = H_fuse.view(N_spectral, -1)
    H_ref_reshaped  = H_ref.view(N_spectral, -1)
    N_pixels = H_fuse_reshaped.shape[1]

    # Calculating inner product
    inner_prod  = torch.nansum(H_fuse_reshaped*H_ref_reshaped, 0)
    fuse_norm   = torch.nansum(H_fuse_reshaped**2, dim=0).sqrt()
    ref_norm    = torch.nansum(H_ref_reshaped**2, dim=0).sqrt()

    # Calculating SAM
    SAM = torch.rad2deg(torch.nansum( torch.acos(inner_prod/(fuse_norm*ref_norm)) )/N_pixels)
    return SAM

# Root-Mean-Squared Error (RMSE)
def RMSE(H_fuse, H_ref):
    # Rehsaping fused and reference data
    H_fuse_reshaped = H_fuse.view(-1)
    H_ref_reshaped = H_ref.view(-1)

    # Calculating RMSE
    RMSE = torch.sqrt(torch.nansum((H_ref_reshaped - H_fuse_reshaped)**2)/H_fuse_reshaped.shape[0])
    return RMSE

# Erreur Relative Globale Adimensionnelle De Synthèse (ERGAS)
def ERGAS(H_fuse, H_ref, beta, *, legacy=False):

    #Compute number of spectral bands
    N_spectral = H_fuse.shape[1]

    # Reshaping images
    H_fuse_reshaped = H_fuse.view(N_spectral, -1)
    H_ref_reshaped = H_ref.view(N_spectral, -1)
    N_pixels = H_fuse_reshaped.shape[1]

    # Calculating RMSE of each band
    rmse = torch.sqrt(torch.nansum((H_ref_reshaped-H_fuse_reshaped)**2, dim=1)/N_pixels)
    mu_ref = torch.mean(H_ref_reshaped, dim=1)

    # Calculating Erreur Relative Globale Adimensionnelle De Synthèse (ERGAS)
    ERGAS = 100*(1/(beta**2 if legacy else beta))*torch.sqrt(torch.nansum(torch.div(rmse, mu_ref)**2)/N_spectral)
    return ERGAS


# Peak SNR (PSNR)
def PSNR(H_fuse, H_ref):
    #Compute number of spectral bands
    N_spectral = H_fuse.shape[1]

    # Reshaping images
    H_fuse_reshaped = H_fuse.view(N_spectral, -1)
    H_ref_reshaped = H_ref.view(N_spectral, -1)

    # Calculating RMSE of each band
    rmse = torch.sqrt(torch.sum((H_ref_reshaped-H_fuse_reshaped)**2, dim=1)/H_fuse_reshaped.shape[1])

    # Calculating max of H_ref for each band
    max_H_ref, _ = torch.max(H_ref_reshaped, dim=1)

    # Calculating PSNR
    PSNR = torch.nansum(10*torch.log10(torch.div(max_H_ref, rmse)**2))/N_spectral

    return PSNR


def legacy_ergas(prediction, reference, beta):
    """기존 구현의 1/beta² 계수와 나머지 집계를 유지합니다."""
    return ERGAS(prediction, reference, beta, legacy=True)


def _images(prediction, reference):
    if prediction.shape != reference.shape or prediction.ndim != 4 or not all(prediction.shape):
        raise ValueError("예측과 참조는 shape가 같은 비어 있지 않은 NCHW 배열이어야 합니다.")
    prediction = prediction.flatten(2).double()
    reference = reference.flatten(2).double()
    if not torch.isfinite(prediction).all() or not torch.isfinite(reference).all():
        raise ValueError("예측 또는 참조에 NaN/Inf가 있습니다.")
    return prediction, reference


def evaluate_pair(prediction, reference, *, data_range, beta):
    """패치별 지표 벡터를 반환합니다. 정의되지 않는 패치에는 NaN을 사용합니다."""
    if not math.isfinite(data_range) or not data_range > 0:
        raise ValueError("data_range는 유한한 양수여야 합니다.")
    if not math.isfinite(beta) or not beta >= 1:
        raise ValueError("beta는 HR/LR의 선형 배율이며 1 이상이어야 합니다.")
    prediction, reference = _images(prediction, reference)
    error = prediction - reference
    band_mse = error.square().mean(dim=2)
    mse = band_mse.mean(dim=1)

    pred_centered = prediction - prediction.mean(dim=2, keepdim=True)
    ref_centered = reference - reference.mean(dim=2, keepdim=True)
    cc = (pred_centered * ref_centered).sum(dim=2)
    cc /= pred_centered.norm(dim=2) * ref_centered.norm(dim=2)

    cosine = (prediction * reference).sum(dim=1)
    cosine /= prediction.norm(dim=1) * reference.norm(dim=1)
    sam = cosine.clamp(-1, 1).acos().rad2deg().nanmean(dim=1)

    reference_mean = reference.mean(dim=2)
    relative_mse = band_mse / reference_mean.square()
    relative_mse = torch.where((reference_mean == 0) & (band_mse == 0), 0, relative_mse)
    return {
        "cc": cc.clamp(-1, 1).nanmean(dim=1),
        "sam": sam,
        "rmse": mse.sqrt(),
        "mae": error.abs().mean(dim=(1, 2)),
        "ergas": 100 / beta * relative_mse.mean(dim=1).sqrt(),
        "psnr": 20 * math.log10(data_range) - 10 * mse.log10(),
    }


def historical_metrics(prediction, reference, *, beta, legacy=False):
    """기록 비교용 지표를 반올림한 단일 패치에서 계산합니다."""
    _images(prediction, reference)
    if prediction.shape[0] != 1:
        raise ValueError("기존 평가 프로토콜은 한 번에 한 패치만 지원합니다.")
    prediction, reference = prediction.contiguous(), reference.contiguous()
    ref_peak = reference.max()
    rmse = RMSE(prediction, reference)
    return {
        "cc": cross_correlation(prediction, reference),
        "sam": SAM(prediction, reference),
        "rmse": rmse / ref_peak if ref_peak > 0 else rmse.new_tensor(float("nan")),
        "ergas": ERGAS(prediction, reference, beta, legacy=legacy),
        "psnr": PSNR(prediction, reference),
    }
