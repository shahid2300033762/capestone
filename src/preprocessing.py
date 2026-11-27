import os
import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_FUNDUS_DETECTOR_MODEL = None


def get_or_load_fundus_detector(detector_path: str = "models/fundus_detector.pth", device: torch.device = None):
    """Singleton model cache loader for Stage 1 binary Fundus vs Non-Fundus detector."""
    global _FUNDUS_DETECTOR_MODEL
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if _FUNDUS_DETECTOR_MODEL is not None:
        return _FUNDUS_DETECTOR_MODEL

    if not os.path.exists(detector_path):
        return None

    try:
        import torchvision.models as models
        class FundusBinaryModel(torch.nn.Module):
            def __init__(self):
                super(FundusBinaryModel, self).__init__()
                self.backbone = models.resnet18(weights=None)
                in_features = self.backbone.fc.in_features
                self.backbone.fc = torch.nn.Linear(in_features, 2)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.backbone(x)

        model = FundusBinaryModel().to(device)
        model.load_state_dict(torch.load(detector_path, map_location=device))
        model.eval()
        _FUNDUS_DETECTOR_MODEL = model
        return _FUNDUS_DETECTOR_MODEL
    except Exception:
        return None

def validate_fundus_image(pil_img: Image.Image) -> dict:
    """
    Two-Stage Fundus Validation & Quality Gate:
    1. Stage 1 Binary Neural Network Fundus Detector (Fundus vs Non-Fundus).
    2. Structural, optical aperture, color profile, and exposure quality checks.

    Returns dict with keys:
        - is_valid (bool): True if suitable for DR classification.
        - status_code (str): "VALID_FUNDUS", "NON_FUNDUS", "UNCERTAIN", or "POOR_QUALITY".
        - reason (str): Technical explanation.
        - user_message (str): Professional user-facing explanation message.
    """
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    img_np = np.array(pil_img)
    h, w, c = img_np.shape

    # 0. Stage 1 Binary Neural Network Fundus Detector
    detector = get_or_load_fundus_detector()
    p_fundus = 1.0
    p_non_fundus = 0.0

    if detector is not None:
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            detector_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            det_tensor = detector_transform(pil_img).unsqueeze(0).to(device)
            with torch.no_grad():
                det_logits = detector(det_tensor)
                det_probs = torch.softmax(det_logits, dim=1)[0]
                p_non_fundus = float(det_probs[0].item())
                p_fundus = float(det_probs[1].item())

            # Decision Rules with Rejection & Uncertain States
            if p_fundus < 0.45 or p_non_fundus >= 0.55:
                return {
                    "is_valid": False,
                    "status_code": "NON_FUNDUS",
                    "reason": f"Stage 1 Fundus Detector assigned high non-fundus probability ({p_non_fundus*100:.1f}%).",
                    "user_message": "Non-Fundus Image Detected: The uploaded image does not appear to be a color retinal fundus photograph (it looks like a document, handwritten notes, screenshot, or general non-eye photograph).",
                    "p_fundus": p_fundus,
                    "p_non_fundus": p_non_fundus
                }
            elif 0.45 <= p_fundus < 0.85:
                return {
                    "is_valid": False,
                    "status_code": "UNCERTAIN",
                    "reason": f"Stage 1 Fundus Detector probability ({p_fundus*100:.1f}%) is uncertain (< 85%).",
                    "user_message": "Image Could Not Be Validated: RetinaGuard AI could not confirm with high confidence that the uploaded image is a valid color retinal fundus photograph.",
                    "p_fundus": p_fundus,
                    "p_non_fundus": p_non_fundus
                }
        except Exception:
            pass

    # 1. Dimension & Aspect Ratio Check
    if h < 80 or w < 80:
        return {
            "is_valid": False,
            "status_code": "NON_FUNDUS",
            "reason": f"Image resolution ({w}x{h}) is too small.",
            "user_message": "Invalid Image Dimensions: The uploaded image resolution is too small to represent a clinical retinal fundus photograph.",
            "p_fundus": p_fundus
        }


    aspect_ratio = float(w) / float(h)
    if aspect_ratio < 0.4 or aspect_ratio > 2.5:
        return {
            "is_valid": False,
            "status_code": "INVALID_NON_FUNDUS",
            "reason": f"Extreme aspect ratio ({aspect_ratio:.2f}).",
            "user_message": "Invalid Aspect Ratio: The uploaded image has an unnatural aspect ratio for a circular retinal fundus photograph."
        }

    # 2. Outer Corner Background Brightness Check
    # Ophthalmoscope retinal fundus images have dark/black outer borders outside the circular field of view.
    ch = max(4, int(h * 0.05))
    cw = max(4, int(w * 0.05))
    tl = img_np[:ch, :cw]
    tr = img_np[:ch, -cw:]
    bl = img_np[-ch:, :cw]
    br = img_np[-ch:, -cw:]

    corners_mean = float((np.mean(tl) + np.mean(tr) + np.mean(bl) + np.mean(br)) / 4.0)
    if corners_mean > 85.0:
        return {
            "is_valid": False,
            "status_code": "INVALID_NON_FUNDUS",
            "reason": f"Light background corners (mean intensity = {corners_mean:.1f}).",
            "user_message": "Non-Fundus Image Detected: The uploaded image has light background corners, characteristic of documents, textbook pages, screenshots, or general non-eye photographs."
        }

    # 3. Foreground Retinal Coverage & Mask Analysis
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    foreground_mask = gray > 15
    total_pixels = h * w
    foreground_pixels = int(np.sum(foreground_mask))
    coverage_ratio = float(foreground_pixels) / float(total_pixels)

    if coverage_ratio < 0.15:
        return {
            "is_valid": False,
            "status_code": "POOR_QUALITY",
            "reason": f"Insufficient foreground coverage ({coverage_ratio*100:.1f}%).",
            "user_message": "Image Quality Insufficient: The image appears largely blank or dark, with insufficient retinal field coverage."
        }

    if coverage_ratio > 0.98 and corners_mean > 50.0:
        return {
            "is_valid": False,
            "status_code": "INVALID_NON_FUNDUS",
            "reason": "Full-frame non-black image without circular pupil mask.",
            "user_message": "Non-Fundus Image Detected: The uploaded image lacks the circular aperture or vignetting typical of retinal fundus camera captures."
        }

    # 4. Retinal Color Profile Check (Hemoglobin & Melanin Pigmentation)
    r_mean = float(np.mean(img_np[:, :, 0][foreground_mask]))
    g_mean = float(np.mean(img_np[:, :, 1][foreground_mask]))
    b_mean = float(np.mean(img_np[:, :, 2][foreground_mask]))

    # Retinal fundus photographs are predominantly reddish/orange.
    if r_mean < g_mean * 0.92 or r_mean < b_mean * 1.10:
        return {
            "is_valid": False,
            "status_code": "INVALID_NON_FUNDUS",
            "reason": f"Non-retinal color ratios (R={r_mean:.1f}, G={g_mean:.1f}, B={b_mean:.1f}).",
            "user_message": "Non-Fundus Image Detected: The image color profile lacks the characteristic reddish-orange hue of color retinal fundus photography."
        }

    # 5. Exposure Quality Checks (Severe Darkness or Overexposure)
    fg_mean = float(np.mean(gray[foreground_mask]))
    if fg_mean < 25.0:
        return {
            "is_valid": False,
            "status_code": "POOR_QUALITY",
            "reason": f"Severely underexposed (fg_mean = {fg_mean:.1f}).",
            "user_message": "Image Quality Insufficient: The retinal image is severely dark and underexposed to permit diagnostic classification."
        }

    overexposed_pixels = np.sum((img_np[:, :, 0] > 248) & (img_np[:, :, 1] > 248) & (img_np[:, :, 2] > 248))
    overexposed_ratio = float(overexposed_pixels) / float(foreground_pixels + 1e-5)
    if overexposed_ratio > 0.35:
        return {
            "is_valid": False,
            "status_code": "POOR_QUALITY",
            "reason": f"Severely overexposed ({overexposed_ratio*100:.1f}% saturated pixels).",
            "user_message": "Image Quality Insufficient: The retinal image is severely overexposed/blown out with excessive flash glare."
        }

    # 6. Blurriness Check (Laplacian Variance)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if laplacian_var < 10.0:
        return {
            "is_valid": False,
            "status_code": "POOR_QUALITY",
            "reason": f"Severely blurred (Laplacian variance = {laplacian_var:.1f}).",
            "user_message": "Image Quality Insufficient: The uploaded image is severely out of focus or blurred."
        }

    return {
        "is_valid": True,
        "status_code": "VALID_FUNDUS",
        "reason": "Passed all fundus structural and quality checks.",
        "user_message": "Valid Retinal Fundus Photograph",
        "details": {
            "corners_mean": corners_mean,
            "coverage_ratio": coverage_ratio,
            "color_means": (r_mean, g_mean, b_mean),
            "laplacian_var": laplacian_var
        }
    }

def is_retinal_fundus_image(pil_img: Image.Image) -> tuple[bool, str]:
    """Backward-compatible boolean wrapper for fundus image validation."""
    res = validate_fundus_image(pil_img)
    return res["is_valid"], res["user_message"]



def crop_retina_circle(img_np: np.ndarray, tol: int = 7) -> np.ndarray:
    """Crop black border around fundus circle."""
    if img_np.ndim == 2:
        mask = img_np > tol
        if not np.any(mask):
            return img_np
        return img_np[np.ix_(mask.any(1), mask.any(0))]
    elif img_np.ndim == 3:
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        mask = gray > tol
        check_shape = img_np[:, :, 0][np.ix_(mask.any(1), mask.any(0))].shape
        if 0 in check_shape:
            return img_np
        else:
            img1 = img_np[:, :, 0][np.ix_(mask.any(1), mask.any(0))]
            img2 = img_np[:, :, 1][np.ix_(mask.any(1), mask.any(0))]
            img3 = img_np[:, :, 2][np.ix_(mask.any(1), mask.any(0))]
            return np.stack([img1, img2, img3], axis=-1)
    return img_np

def apply_ben_graham_preprocessing(pil_img: Image.Image, image_size: int = 288, sigma_ratio: float = 30.0) -> Image.Image:
    """
    Ben Graham's local color subtraction & retinal crop pipeline:
    1. Crop dark non-retina borders.
    2. Resize to target dimensions.
    3. Subtract Gaussian blurred local mean image color.
    4. Blend with original image to sharpen vascular structures and lesions.
    """
    img_np = np.array(pil_img)
    if img_np.ndim != 3 or img_np.shape[2] != 3:
        img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)

    cropped = crop_retina_circle(img_np)
    resized = cv2.resize(cropped, (image_size, image_size), interpolation=cv2.INTER_AREA)

    # Local mean subtraction
    sigma = image_size / sigma_ratio
    blurred = cv2.GaussianBlur(resized, (0, 0), sigmaX=sigma, sigmaY=sigma)
    processed = cv2.addWeighted(resized, 4.0, blurred, -4.0, 128)

    # Apply circular mask to cleanly mask background artifacts outside pupil
    height, width, _ = processed.shape
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(mask, (int(width / 2), int(height / 2)), int(min(width, height) * 0.48), 1, -1)
    processed = cv2.bitwise_and(processed, processed, mask=mask)

    return Image.fromarray(processed)

class BenGrahamTransform:
    """Custom torchvision transform wrapper for Ben Graham preprocessing."""
    def __init__(self, image_size: int = 288):
        self.image_size = image_size

    def __call__(self, img: Image.Image) -> Image.Image:
        return apply_ben_graham_preprocessing(img, image_size=self.image_size)

def get_train_transforms(image_size: int = 288, enhanced: bool = True, use_ben_graham: bool = True) -> transforms.Compose:
    """Data augmentation pipeline for training set ONLY."""
    transform_list = []
    if use_ben_graham:
        transform_list.append(BenGrahamTransform(image_size=image_size))

    transform_list.append(transforms.Resize((image_size, image_size)))

    if enhanced:
        transform_list.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=180),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.04, 0.04), scale=(0.95, 1.05)),
        ])
    else:
        transform_list.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
        ])

    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    return transforms.Compose(transform_list)

def get_val_test_transforms(image_size: int = 288, use_ben_graham: bool = True) -> transforms.Compose:
    """Deterministic preprocessing pipeline for Validation and Test sets."""
    transform_list = []
    if use_ben_graham:
        transform_list.append(BenGrahamTransform(image_size=image_size))

    transform_list.extend([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    return transforms.Compose(transform_list)

def preprocess_image_for_inference(pil_image: Image.Image, image_size: int = 288, use_ben_graham: bool = True) -> torch.Tensor:
    """Preprocess a single PIL image for model inference."""
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    transform = get_val_test_transforms(image_size=image_size, use_ben_graham=use_ben_graham)
    tensor = transform(pil_image)
    return tensor.unsqueeze(0)

