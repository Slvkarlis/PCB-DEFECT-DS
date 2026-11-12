"""Photometric augmentation presets (Albumentations lists passed to Ultralytics `augmentations=`).

Ultralytics already applies geometric augmentation (mosaic, scale, translate, flips) and a mild
HSV jitter. The "pcb_photometric" preset adds what changes between real inspection setups:
  - solder-mask / laminate / copper colour  -> strong hue rotation (set in hyper-params), channel
    swaps, grayscale, colour-space jitter
  - lighting                                -> brightness/contrast, gamma, CLAHE, shadows
  - optics / sensor                         -> Gaussian/motion blur, defocus, noise, JPEG artefacts
Only image-level (photometric) transforms: boxes are unchanged.
"""
from __future__ import annotations


def preset(name: str | None):
    if name in (None, "none"):
        return None
    import albumentations as A

    if name == "pcb_photometric":
        return [
            A.ToGray(p=0.10),
            A.ChannelShuffle(p=0.10),
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
            A.RandomGamma(gamma_limit=(60, 160), p=0.3),
            A.CLAHE(clip_limit=3.0, p=0.10),
            A.RandomShadow(p=0.10),
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 7)),
                A.MotionBlur(blur_limit=(3, 7)),
                A.Defocus(radius=(1, 3)),
            ], p=0.25),
            A.OneOf([
                A.GaussNoise(std_range=(0.02, 0.08)),
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5)),
            ], p=0.25),
            A.ImageCompression(quality_range=(40, 95), p=0.25),
        ]
    raise ValueError(f"unknown augmentation preset {name!r}")


# Ultralytics hyper-parameters that go with the preset (hue: any solder-mask colour, BGR swaps)
HYP = {
    "pcb_photometric": {"hsv_h": 0.5, "hsv_s": 0.8, "hsv_v": 0.5, "bgr": 0.2},
}
