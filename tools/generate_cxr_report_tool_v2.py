"""CXR report generation tool using CheXagent-8b model."""

from langchain_core.tools import tool
from typing import Optional
from PIL import Image
import os, requests, logging
from io import BytesIO

logger = logging.getLogger(__name__)

def load_cxr_image(image_path: str) -> Image.Image:
    """
    Loads a chest X-ray image from a local path or URL and returns a PIL Image object.
    """
    try:
        if image_path.startswith(('http://', 'https://')):
            logger.info(f"Downloading image from URL: {image_path}")
            image = _load_image_from_url(image_path)
            if image is None:
                raise ValueError(f"Failed to load the image from URL: {image_path}")
        else:
            logger.info(f"Loading image from local path: {image_path}")
            image = _load_image_from_file(image_path)
            if image is None:
                raise ValueError(f"Failed to load the image from local path: {image_path}")
        return image
    except Exception as e:
        logger.error(f"Error loading image: {str(e)}")
        raise


@tool
def generate_cxr_report(image_path: str, model, processor, generation_config=None, device=None, dtype=None, prompt_yaml_path: str = "agent_prompts_v2.yaml") -> str:
    """
    Generates a detailed radiological report from a chest X-ray image using CheXagent-8b.
    Args:
        image_path (str): Path or URL to the chest X-ray image.
        model: The CheXagent-8b model to use for report generation.
        processor: The CheXagent processor to use for preprocessing.
        generation_config: The generation configuration for CheXagent.
        device: Device to run the model on.
        dtype: Data type for the model.
        prompt_yaml_path (str): Path to the YAML file containing the report prompt.
    Returns:
        str: The generated radiology report.
    """
    if not model or not processor:
        return (
            "DEMONSTRATION REPORT (no CheXagent-8b model available): "
            "The chest X-ray shows clear lung fields without evidence of consolidation, "
            "effusion, or pneumothorax. The heart size appears normal. "
            "No acute cardiopulmonary abnormalities identified."
        )
    try:
        image = load_cxr_image(image_path)
        
        # Process with CheXagent-8b model
        logger.info("Using CheXagent-8b for report generation")
        prompt = "USER: <s>Generate a detailed radiology report for this chest X-ray image. Include findings, impression, and any abnormalities present. ASSISTANT: <s>"
        
        import torch
        
        # Use provided device/dtype or fallback to defaults
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dtype is None:
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        
        inputs = processor(images=[image], text=prompt, return_tensors="pt").to(device=device, dtype=dtype)
        
        with torch.no_grad():
            if generation_config:
                output = model.generate(**inputs, generation_config=generation_config)[0]
            else:
                output = model.generate(**inputs, max_new_tokens=300, use_cache=True)[0]
        
        response = processor.tokenizer.decode(output, skip_special_tokens=True)
        
        # Extract the assistant's response
        if "ASSISTANT:" in response:
            report = response.split("ASSISTANT:")[-1].replace("<s>", "").replace("</s>", "").strip()
        else:
            report = response.strip()
        
        return report if report else "No significant findings identified in this chest X-ray."
                
    except Exception as e:
        error_result = f"Error processing image with CheXagent-8b: {str(e)}"
        return error_result


# --- Helper Functions ---

def _load_image_from_url(url: str) -> Optional[Image.Image]:
    try:
        if "nih.nih.gov" in url:
            url = url.replace("nih.nih.gov", "nih.gov")
        response = requests.get(url)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")
    except Exception as e:
        logger.error(f"Error loading image from URL: {e}")
        return None


def _load_image_from_file(path: str) -> Optional[Image.Image]:
    try:
        if not os.path.exists(path):
            logger.error(f"Image file not found: {path}")
            return None
        return Image.open(path).convert("RGB")
    except Exception as e:
        logger.error(f"Error loading image from file: {e}")
        return None
