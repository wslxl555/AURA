from typing import Optional, Dict, List
from PIL import Image
import os
import logging
import numpy as np
import torch
import torchvision
import skimage
import torchxrayvision as xrv
from langchain_core.tools import tool

logger = logging.getLogger(__name__)

# Model and transform singletons
_model = None
_transform = None
_device = "cuda" if torch.cuda.is_available() else "cpu"


def _load_model():
    global _model, _transform
    if _model is None:
        try:
            logger.info("Loading TorchXrayVision DenseNet121 model with CheXpert weights...")
            _model = xrv.models.DenseNet(weights="densenet121-res224-chex")
            _model.to(_device)
            _model.eval()
            _transform = torchvision.transforms.Compose([
                xrv.datasets.XRayCenterCrop(),
                xrv.datasets.XRayResizer(224)
            ])
            logger.info(f"TorchXrayVision model loaded successfully on {_device}")
            logger.info(f"Model pathologies: {_model.pathologies}")
        except Exception as e:
            logger.error(f"Failed to load TorchXrayVision model: {e}")
            raise


def _preprocess_image(image_path: str) -> torch.Tensor:
    try:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        img = skimage.io.imread(image_path)
        if len(img.shape) == 3:
            if img.shape[2] == 4:
                img = img[:, :, :3]
            img = img.mean(2)
        elif len(img.shape) == 2:
            pass
        else:
            raise ValueError(f"Unsupported image shape: {img.shape}")
        img = xrv.datasets.normalize(img, 255)
        img = img[None, ...]
        img = _transform(img)
        img_tensor = torch.from_numpy(img).float()
        logger.info(f"Preprocessed image shape: {img_tensor.shape}")
        return img_tensor
    except Exception as e:
        logger.error(f"Error preprocessing image {image_path}: {e}")
        raise


def _normalize_images_for_comparison(img1_path: str, img2_path: str) -> tuple:
    try:
        img1_tensor = _preprocess_image(img1_path)
        img2_tensor = _preprocess_image(img2_path)
        if img1_tensor.shape != img2_tensor.shape:
            logger.warning(f"Shape mismatch detected - Original: {img1_tensor.shape}, Counterfactual: {img2_tensor.shape}")
            target_shape = (1, 224, 224)
            if img1_tensor.shape != target_shape:
                img1_tensor = torch.nn.functional.interpolate(
                    img1_tensor.unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=False
                ).squeeze(0)
            if img2_tensor.shape != target_shape:
                img2_tensor = torch.nn.functional.interpolate(
                    img2_tensor.unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=False
                ).squeeze(0)
            logger.info(f"🔧 Normalized both images to shape: {img1_tensor.shape}")
        img1_flat = img1_tensor.flatten()
        img2_flat = img2_tensor.flatten()
        img1_mean, img1_std = img1_flat.mean(), img1_flat.std()
        img2_mean, img2_std = img2_flat.mean(), img2_flat.std()
        if img2_std > 1e-6:
            img2_normalized = (img2_tensor - img2_mean) * (img1_std / img2_std) + img1_mean
            img2_normalized = torch.clamp(img2_normalized, -1024, 1024)
            logger.info(f"🔧 Intensity normalization applied - Original std: {img2_std:.3f} -> {img1_std:.3f}")
            return img1_tensor, img2_normalized
        else:
            logger.warning(f"⚠️ Skipping intensity normalization - insufficient variation (std={img2_std:.6f})")
            return img1_tensor, img2_tensor
    except Exception as e:
        logger.error(f"Error normalizing images for comparison: {e}")
        raise


def _map_report_to_pathologies(medical_report: str) -> List[str]:
    if not medical_report:
        return []
    pathology_mapping = {
        'effusion': ['Effusion'],
        'pleural effusion': ['Effusion'],
        'fluid': ['Effusion'],
        'pneumonia': ['Pneumonia', 'Infiltration'],
        'consolidation': ['Consolidation'],
        'infiltration': ['Infiltration', 'Pneumonia'],
        'infection': ['Pneumonia', 'Infiltration'],
        'pneumothorax': ['Pneumothorax'],
        'collapsed lung': ['Pneumothorax'],
        'cardiomegaly': ['Cardiomegaly'],
        'enlarged heart': ['Cardiomegaly'],
        'heart': ['Cardiomegaly', 'Enlarged Cardiomediastinum'],
        'opacity': ['Lung Opacity', 'Infiltration'],
        'opacification': ['Lung Opacity'],
        'atelectasis': ['Atelectasis'],
        'collapse': ['Atelectasis'],
        'nodule': ['Nodule'],
        'mass': ['Mass'],
        'lesion': ['Lung Lesion', 'Mass', 'Nodule'],
        'edema': ['Edema'],
        'pulmonary edema': ['Edema'],
        'emphysema': ['Emphysema'],
        'fibrosis': ['Fibrosis'],
        'thickening': ['Pleural_Thickening'],
        'fracture': ['Fracture'],
        'hernia': ['Hernia']
    }
    report_lower = medical_report.lower()
    relevant_pathologies = set()
    for term, pathologies in pathology_mapping.items():
        if term in report_lower:
            relevant_pathologies.update(pathologies)
            logger.info(f"📋 Found '{term}' in report, mapping to: {pathologies}")
    result = list(relevant_pathologies)
    logger.info(f"📋 Mapped medical report to {len(result)} relevant pathologies: {result}")
    return result


@tool
def detect_pathologies(
    image_path: str,
    threshold: Optional[float] = 0.5,
    top_k: Optional[int] = 5,
    counterfactual_image_path: Optional[str] = None,
    target_pathologies: Optional[List[str]] = None
) -> Dict:
    """
    Detects pathological conditions in chest X-ray images using TorchXrayVision DenseNet model.
    Can perform single image analysis OR comparative analysis between original and counterfactual images.

    Args:
        image_path: Path to the chest X-ray image file
        threshold: Probability threshold for considering a pathology positive (default: 0.5)
        top_k: Number of top pathologies to return (default: 5)
        counterfactual_image_path: Path to counterfactual image for comparison analysis (optional)
        target_pathologies: List of specific pathologies to focus delta analysis on (optional)

    Returns:
        Dict with pathology predictions and comparison analysis if counterfactual provided
    """
    logger.info(f"TorchXrayVision pathology detection for: {image_path}")
    try:
        _load_model()
        is_comparison = counterfactual_image_path is not None
        if is_comparison:
            logger.info(f"🔬 COMPARISON MODE: Analyzing original vs counterfactual")
            img1_tensor, img2_tensor = _normalize_images_for_comparison(image_path, counterfactual_image_path)
            img1_tensor = img1_tensor.to(_device)
            img2_tensor = img2_tensor.to(_device)
            if len(img1_tensor.shape) == 3:
                img1_tensor = img1_tensor[None, ...]
            if len(img2_tensor.shape) == 3:
                img2_tensor = img2_tensor[None, ...]
            with torch.no_grad():
                outputs1 = _model(img1_tensor)
                outputs2 = _model(img2_tensor)
            predictions1 = outputs1[0].detach().cpu().numpy()
            predictions2 = outputs2[0].detach().cpu().numpy()
            valid_pathologies = [(i, name) for i, name in enumerate(_model.pathologies) if name.strip()]
            pathologies_dict1 = {name: predictions1[i] for i, name in valid_pathologies}
            pathologies_dict2 = {name: predictions2[i] for i, name in valid_pathologies}
            pathology_deltas = {name: float(predictions1[i] - predictions2[i]) for i, name in valid_pathologies}
            predictions = predictions1
            pathologies_dict = pathologies_dict1
        else:
            logger.info(f"🔍 SINGLE IMAGE MODE: Analyzing pathologies")
            img_tensor = _preprocess_image(image_path)
            img_tensor = img_tensor.to(_device)
            if len(img_tensor.shape) == 3:
                img_tensor = img_tensor[None, ...]
            with torch.no_grad():
                outputs = _model(img_tensor)
            predictions = outputs[0].detach().cpu().numpy()
            valid_pathologies = [(i, name) for i, name in enumerate(_model.pathologies) if name.strip()]
            pathologies_dict = {name: predictions[i] for i, name in valid_pathologies}
        sorted_pathologies = sorted(pathologies_dict.items(), key=lambda x: x[1], reverse=True)
        top_pathologies = [
            {"name": name, "probability": float(prob)}
            for name, prob in sorted_pathologies[:top_k]
        ]
        positive_pathologies = [
            {"name": name, "probability": float(prob)}
            for name, prob in pathologies_dict.items()
            if prob >= threshold
        ]
        positive_pathologies.sort(key=lambda x: x["probability"], reverse=True)
        all_pathologies = {name: float(prob) for name, prob in pathologies_dict.items()}
        logger.info(f"Detected {len(positive_pathologies)} pathologies above threshold {threshold}")
        logger.info(f"Top pathology: {sorted_pathologies[0][0]} ({sorted_pathologies[0][1]:.3f})")
        result = {
            "image_path": image_path,
            "pathologies": all_pathologies,
            "top_pathologies": top_pathologies,
            "positive_pathologies": positive_pathologies,
            "threshold_used": threshold,
            "model_used": "densenet121-res224-chex",
            "total_pathologies": len([name for name in _model.pathologies if name.strip()]),
            "max_probability": float(max(predictions)),
            "mean_probability": float(np.mean(predictions)),
            "pathology_list": [name for name in _model.pathologies if name.strip()]
        }
        if is_comparison:
            logger.info(f"🔬 Adding comparison analysis data")
            all_pathologies_cf = {name: float(prob) for name, prob in pathologies_dict2.items()}
            significant_deltas = [
                {"name": name, "original": float(pathologies_dict1[name]),
                 "counterfactual": float(pathologies_dict2[name]), "delta": float(delta)}
                for name, delta in pathology_deltas.items()
                if abs(delta) > 0.05
            ]
            significant_deltas.sort(key=lambda x: abs(x["delta"]), reverse=True)
            focused_analysis = []
            if target_pathologies:
                for target_pathology in target_pathologies:
                    matched_pathology = None
                    if target_pathology in pathology_deltas:
                        matched_pathology = target_pathology
                    else:
                        target_lower = target_pathology.lower()
                        for model_pathology in pathology_deltas.keys():
                            if model_pathology.lower() in target_lower or target_lower in model_pathology.lower():
                                matched_pathology = model_pathology
                                break
                    if matched_pathology:
                        focused_analysis.append({
                            "name": matched_pathology,
                            "original_target": target_pathology,
                            "original": float(pathologies_dict1[matched_pathology]),
                            "counterfactual": float(pathologies_dict2[matched_pathology]),
                            "delta": float(pathology_deltas[matched_pathology]),
                            "effectiveness": "IMPROVED" if pathology_deltas[matched_pathology] > 0.05 else \
                                           "WORSENED" if pathology_deltas[matched_pathology] < -0.05 else "MINIMAL_CHANGE"
                        })
                        logger.info(f"📋 Mapped target '{target_pathology}' to model pathology '{matched_pathology}'")
                    else:
                        logger.warning(f"Target pathology '{target_pathology}' could not be matched to any model pathologies")
                        logger.info(f"Available pathologies: {list(pathology_deltas.keys())}")
            total_positive_delta = sum(max(0, delta) for delta in pathology_deltas.values())
            total_negative_delta = sum(min(0, delta) for delta in pathology_deltas.values())
            net_improvement = total_positive_delta + total_negative_delta
            best_improvement = max(pathology_deltas.items(), key=lambda x: x[1])
            worst_change = min(pathology_deltas.items(), key=lambda x: x[1])
            target_improvement = None
            if target_pathologies and focused_analysis:
                for analysis in focused_analysis:
                    target_improvement = {
                        "pathology": analysis['name'],
                        "delta": analysis['delta'],
                        "effectiveness": analysis['effectiveness'],
                        "original": analysis['original'],
                        "counterfactual": analysis['counterfactual']
                    }
                    break
            result.update({
                "comparison_mode": True,
                "counterfactual_image_path": counterfactual_image_path,
                "counterfactual_pathologies": all_pathologies_cf,
                "pathology_deltas": {name: float(delta) for name, delta in pathology_deltas.items()},
                "significant_changes": significant_deltas,
                "focused_analysis": focused_analysis,
                "target_improvement": target_improvement,
                "effectiveness_metrics": {
                    "net_improvement": float(net_improvement),
                    "total_positive_delta": float(total_positive_delta),
                    "total_negative_delta": float(total_negative_delta),
                    "num_improved": sum(1 for delta in pathology_deltas.values() if delta > 0.05),
                    "num_worsened": sum(1 for delta in pathology_deltas.values() if delta < -0.05),
                    "num_minimal_change": sum(1 for delta in pathology_deltas.values() if abs(delta) <= 0.05)
                },
                "best_improvement": {
                    "pathology": best_improvement[0],
                    "delta": float(best_improvement[1])
                },
                "worst_change": {
                    "pathology": worst_change[0],
                    "delta": float(worst_change[1])
                }
            })
            logger.info(f"✅ Comparison analysis complete - Net improvement: {net_improvement:.3f}")
            logger.info(f"🏆 Best improvement: {best_improvement[0]} ({best_improvement[1]:+.3f})")
            logger.info(f"⚠️ Worst change: {worst_change[0]} ({worst_change[1]:+.3f})")
        return result
    except Exception as e:
        logger.error(f"Error in TorchXrayVision pathology detection: {e}")
        return {"error": str(e)}