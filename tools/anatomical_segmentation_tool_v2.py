"""Anatomical Segmentation Tool using TorchXrayVision's PSPNet Model"""

from typing import Optional, Dict, List
from langchain_core.tools import tool
from PIL import Image
import os
import logging
import numpy as np
import torch
import torchvision.transforms as transforms
import torchxrayvision as xrv
import skimage.io

logger = logging.getLogger(__name__)

# Model and config at module level for reuse
model = None
model_loaded = False
device = "cuda" if torch.cuda.is_available() else "cpu"
available_regions = [
    'Left Clavicle', 'Right Clavicle', 'Left Scapula', 'Right Scapula',
    'Left Lung', 'Right Lung', 'Left Hilus Pulmonis', 'Right Hilus Pulmonis',
    'Heart', 'Aorta', 'Facies Diaphragmatica', 'Mediastinum', 'Weasand', 'Spine'
]
default_regions = ['Left Lung', 'Right Lung']

def _load_model():
    global model, model_loaded
    if not model_loaded:
        try:
            logger.info("Loading TorchXrayVision PSPNet segmentation model...")
            model = xrv.baseline_models.chestx_det.PSPNet()
            model.to(device)
            model.eval()
            logger.info(f"PSPNet model loaded successfully on {device}")
            logger.info(f"Available anatomical regions: {model.targets}")
            model_loaded = True
        except Exception as e:
            logger.error(f"Failed to load PSPNet model: {e}")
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
        img = xrv.datasets.XRayResizer(512)(img[None, ...])[0]
        img_tensor = torch.from_numpy(img).float().unsqueeze(0)
        logger.info(f"Preprocessed image shape for PSPNet: {img_tensor.shape}")
        return img_tensor
    except Exception as e:
        logger.error(f"Error preprocessing image {image_path}: {e}")
        raise

def _infer_target_regions(user_prompt: Optional[str]) -> List[str]:
    if not user_prompt:
        return default_regions
    prompt_lower = user_prompt.lower()
    specific_anatomical_mappings = {
        'left lung': ['Left Lung'],
        'right lung': ['Right Lung'],
        'left clavicle': ['Left Clavicle'],
        'right clavicle': ['Right Clavicle'],
        'left scapula': ['Left Scapula'],
        'right scapula': ['Right Scapula'],
        'left hilus': ['Left Hilus Pulmonis'],
        'right hilus': ['Right Hilus Pulmonis'],
        'left hilum': ['Left Hilus Pulmonis'],
        'right hilum': ['Right Hilus Pulmonis'],
    }
    general_anatomical_mappings = {
        'heart': ['Heart'],
        'cardiac': ['Heart'],
        'mediastinum': ['Mediastinum'],
        'mediastinal': ['Mediastinum'],
        'spine': ['Spine'],
        'aorta': ['Aorta'],
        'lung': ['Left Lung', 'Right Lung'],
        'lungs': ['Left Lung', 'Right Lung'],
        'pulmonary': ['Left Lung', 'Right Lung'],
        'clavicle': ['Left Clavicle', 'Right Clavicle'],
        'scapula': ['Left Scapula', 'Right Scapula'],
        'hilus': ['Left Hilus Pulmonis', 'Right Hilus Pulmonis'],
        'hilum': ['Left Hilus Pulmonis', 'Right Hilus Pulmonis'],
    }
    device_default_mappings = {
        'pacemaker': ['Heart', 'Left Lung'],
        'defibrillator': ['Heart'],
        'icd': ['Heart'],
        'catheter': ['Heart'],
        'tube': ['Left Lung', 'Right Lung'],
        'line': ['Mediastinum'],
        'wire': ['Heart'],
    }
    inferred_regions = []
    found_specific = False
    for term, regions in specific_anatomical_mappings.items():
        if term in prompt_lower:
            inferred_regions.extend(regions)
            found_specific = True
            logger.info(f"Found specific anatomical region '{term}': {regions}")
    if not found_specific:
        found_general = False
        for term, regions in general_anatomical_mappings.items():
            if term in prompt_lower:
                inferred_regions.extend(regions)
                found_general = True
                logger.info(f"Found general anatomical region '{term}': {regions}")
        if not found_general:
            for term, regions in device_default_mappings.items():
                if term in prompt_lower:
                    inferred_regions.extend(regions)
                    logger.info(f"Using device default for '{term}': {regions}")
    if not found_specific and inferred_regions:
        if 'left' in prompt_lower:
            left_filtered = []
            for region in inferred_regions:
                if region in ['Left Lung', 'Right Lung']:
                    left_filtered.append('Left Lung')
                elif region in ['Left Clavicle', 'Right Clavicle']:
                    left_filtered.append('Left Clavicle')
                elif region in ['Left Scapula', 'Right Scapula']:
                    left_filtered.append('Left Scapula')
                elif region in ['Left Hilus Pulmonis', 'Right Hilus Pulmonis']:
                    left_filtered.append('Left Hilus Pulmonis')
                elif 'Left' not in region and 'Right' not in region:
                    left_filtered.append(region)
                elif 'Left' in region:
                    left_filtered.append(region)
            left_filtered = list(dict.fromkeys(left_filtered))
            if left_filtered:
                inferred_regions = left_filtered
                logger.info(f"Applied 'left' modifier: {inferred_regions}")
        elif 'right' in prompt_lower:
            right_filtered = []
            for region in inferred_regions:
                if region in ['Left Lung', 'Right Lung']:
                    right_filtered.append('Right Lung')
                elif region in ['Left Clavicle', 'Right Clavicle']:
                    right_filtered.append('Right Clavicle')
                elif region in ['Left Scapula', 'Right Scapula']:
                    right_filtered.append('Right Scapula')
                elif region in ['Left Hilus Pulmonis', 'Right Hilus Pulmonis']:
                    right_filtered.append('Right Hilus Pulmonis')
                elif 'Left' not in region and 'Right' not in region:
                    right_filtered.append(region)
                elif 'Right' in region:
                    right_filtered.append(region)
            right_filtered = list(dict.fromkeys(right_filtered))
            if right_filtered:
                inferred_regions = right_filtered
                logger.info(f"Applied 'right' modifier: {inferred_regions}")
    seen = set()
    unique_regions = []
    for region in inferred_regions:
        if region not in seen:
            seen.add(region)
            unique_regions.append(region)
    if not unique_regions:
        unique_regions = default_regions
        logger.info(f"No specific regions inferred, using default: {unique_regions}")
    valid_regions = [region for region in unique_regions if region in available_regions]
    if not valid_regions:
        logger.warning(f"No valid regions found, falling back to default: {default_regions}")
        return default_regions
    logger.info(f"Final inferred target regions: {valid_regions}")
    return valid_regions

def _create_combined_mask(segmentation_output: torch.Tensor, target_regions: List[str]) -> Image.Image:
    try:
        seg_probs = segmentation_output[0]
        combined_mask = torch.zeros(512, 512, dtype=torch.float32, device=seg_probs.device)
        for region_name in target_regions:
            if region_name in model.targets:
                region_index = model.targets.index(region_name)
                region_mask = seg_probs[region_index]
                threshold = 0.5
                binary_region_mask = (region_mask > threshold).float()
                combined_mask = torch.maximum(combined_mask, binary_region_mask)
                logger.info(f"Added region '{region_name}' (index {region_index}) to mask")
            else:
                logger.warning(f"Region '{region_name}' not found in model targets: {model.targets}")
        mask_np = (combined_mask.cpu().numpy() * 255).astype(np.uint8)
        mask_pil = Image.fromarray(mask_np, mode='L')
        logger.info(f"Created combined mask for regions: {target_regions}")
        logger.info(f"Mask coverage: {(mask_np > 0).sum()} / {mask_np.size} pixels ({100 * (mask_np > 0).sum() / mask_np.size:.1f}%)")
        return mask_pil
    except Exception as e:
        logger.error(f"Error creating combined mask: {e}")
        raise

@tool
def get_anatomical_mask(
    image_path: str,
    target_regions: Optional[List[str]] = None,
    user_prompt: Optional[str] = None,
    output_path: Optional[str] = None
) -> Dict:
    """
    Generates anatomical region masks using TorchXrayVision's PSPNet segmentation model.
    This tool is specifically designed for "add" operations where you need to target specific anatomical regions.
    """
    logger.info(f"Generating anatomical mask for: {image_path}")
    try:
        _load_model()
        if target_regions:
            final_target_regions = [region for region in target_regions if region in available_regions]
            if not final_target_regions:
                logger.warning(f"None of the specified regions {target_regions} are available. Using default.")
                final_target_regions = default_regions
        else:
            final_target_regions = _infer_target_regions(user_prompt)
        logger.info(f"Using target regions: {final_target_regions}")
        img_tensor = _preprocess_image(image_path)
        img_tensor = img_tensor.to(device)
        with torch.no_grad():
            segmentation_output = model(img_tensor)
        logger.info(f"Segmentation output shape: {segmentation_output.shape}")
        mask_image = _create_combined_mask(segmentation_output, final_target_regions)
        mask_path = None
        logger.info(f"[DEBUG] anatomical_segmentation_tool - output_path parameter: {output_path}")
        if output_path:
            try:
                logger.info(f"[DEBUG] anatomical_segmentation_tool - attempting to save to: {output_path}")
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                mask_image.save(output_path)
                mask_path = output_path
                logger.info(f"Saved anatomical mask to: {output_path}")
                logger.info(f"[DEBUG] anatomical_segmentation_tool - file exists after save: {os.path.exists(output_path)}")
            except Exception as e:
                logger.error(f"[DEBUG] anatomical_segmentation_tool - failed to save mask: {e}")
                mask_path = None
        else:
            logger.warning(f"[DEBUG] anatomical_segmentation_tool - no output_path provided, mask not saved")
        mask_array = np.array(mask_image)
        total_pixels = mask_array.size
        masked_pixels = (mask_array > 127).sum()
        coverage_percentage = (masked_pixels / total_pixels) * 100
        result = {
            "image_path": image_path,
            "mask_image": mask_image,
            "mask_path": mask_path,
            "target_regions": final_target_regions,
            "available_regions": available_regions,
            "coverage_percentage": float(coverage_percentage),
            "masked_pixels": int(masked_pixels),
            "total_pixels": int(total_pixels),
            "mask_size": mask_image.size,
            "segmentation_successful": True
        }
        logger.info(f"✅ Anatomical mask generation successful")
        logger.info(f"   Target regions: {final_target_regions}")
        logger.info(f"   Coverage: {coverage_percentage:.1f}% ({masked_pixels}/{total_pixels} pixels)")
        return result
    except Exception as e:
        logger.error(f"Error in anatomical mask generation: {e}")
        return {
            "error": str(e),
            "image_path": image_path,
            "segmentation_successful": False
        }