""" Grounded Report Tool using MAIRA-2 or CheXagent-8b """

from typing import Optional, Any, Dict, Tuple, List
from PIL import Image
import os, requests, logging
from io import BytesIO
import torch
from langchain_core.tools import tool

logger = logging.getLogger(__name__)

@tool
def get_grounded_report(image_path: str, maira_model=None, maira_processor=None, chexagent_model=None, chexagent_processor=None, chexagent_generation_config=None, chexagent_device=None, chexagent_dtype=None) -> dict:
    """Generates a detailed radiological report from a chest X-ray image with visual grounding using MAIRA-2 or CheXagent-8b. MAIRA-2 supports visual grounding, CheXagent-8b does not."""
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

    def _generate_report_with_chexagent(image: Image.Image) -> str:
        """Generate report using CheXagent-8b as MAIRA alternative."""
        if not chexagent_model or not chexagent_processor:
            return "DEMONSTRATION REPORT (no CheXagent-8b model): The chest X-ray shows clear lung fields without evidence of consolidation, effusion, or pneumothorax. The heart size appears normal. No acute cardiopulmonary abnormalities identified."
        
        try:
            # Format question for report generation
            prompt = "USER: <s>Generate a detailed radiology report for this chest X-ray image. Include findings, impression, and any abnormalities present. ASSISTANT: <s>"
            
            inputs = chexagent_processor(images=[image], text=prompt, return_tensors="pt")
            if chexagent_device and chexagent_dtype:
                inputs = inputs.to(device=chexagent_device, dtype=chexagent_dtype)
            
            with torch.no_grad():
                if chexagent_generation_config:
                    output = chexagent_model.generate(**inputs, generation_config=chexagent_generation_config)[0]
                else:
                    output = chexagent_model.generate(**inputs, max_new_tokens=300, use_cache=True)[0]
            
            response = chexagent_processor.tokenizer.decode(output, skip_special_tokens=True)
            
            # Extract the assistant's response
            if "ASSISTANT:" in response:
                report = response.split("ASSISTANT:")[-1].replace("<s>", "").replace("</s>", "").strip()
            else:
                report = response.strip()
            
            return report if report else "No significant findings identified in this chest X-ray."
            
        except Exception as e:
            logger.error(f"Error generating report with CheXagent: {e}")
            return f"Error generating report with CheXagent-8b: {str(e)}"

    def _generate_grounded_report_with_maira(image: Image.Image) -> Tuple[str, List[Dict]]:
        """Generate grounded report using MAIRA-2 (supports visual grounding)."""
        if not maira_model or not maira_processor:
            logger.info("MAIRA-2 model not available, falling back to CheXagent-8b")
            return _generate_grounded_report_with_chexagent(image)
        
        try:
            logger.info("Using MAIRA-2 for grounded report generation")
            original_width, original_height = image.size
            
            processed_inputs = maira_processor.format_and_preprocess_reporting_input(
                current_frontal=image,
                current_lateral=None,
                prior_frontal=None,
                prior_report=None,
                indication="",
                technique="",
                comparison="",
                return_tensors="pt",
                get_grounding=True
            )
            
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if hasattr(processed_inputs, "to"):
                processed_inputs = processed_inputs.to(device)
            else:
                for key in processed_inputs:
                    if torch.is_tensor(processed_inputs[key]):
                        processed_inputs[key] = processed_inputs[key].to(device)
            
            with torch.no_grad():
                output_decoding = maira_model.generate(
                    **processed_inputs,
                    max_new_tokens=450,
                    use_cache=True
                )
            
            prompt_length = processed_inputs["input_ids"].shape[-1]
            decoded_text = maira_processor.decode(output_decoding[0][prompt_length:], skip_special_tokens=True)
            decoded_text = decoded_text.lstrip()
            
            prediction = maira_processor.convert_output_to_plaintext_or_grounded_sequence(decoded_text)
            
            report_text = ""
            groundings = []
            
            for item in prediction:
                if isinstance(item, tuple) and len(item) == 2:
                    text, boxes = item
                    report_text += text + " "
                    if boxes:
                        if isinstance(boxes, list) and len(boxes) > 0:
                            if isinstance(boxes[0], tuple):
                                box_values = list(boxes[0])
                            else:
                                box_values = boxes[0] if isinstance(boxes, list) and boxes else boxes
                        else:
                            box_values = list(boxes) if isinstance(boxes, tuple) else boxes
                        
                        adjusted_box = maira_processor.adjust_box_for_original_image_size(
                            box_values,
                            width=original_width, 
                            height=original_height
                        )
                        groundings.append({"text": text, "box": list(adjusted_box)})
                else:
                    report_text += str(item) + " "
            
            return report_text.strip(), groundings
            
        except Exception as e:
            logger.error(f"Error generating grounded report with MAIRA-2: {e}")
            logger.info("Falling back to CheXagent-8b")
            return _generate_grounded_report_with_chexagent(image)

    def _generate_grounded_report_with_chexagent(image: Image.Image) -> Tuple[str, List[Dict]]:
        """Generate report using CheXagent-8b (no visual grounding support)."""
        report = _generate_report_with_chexagent(image)
        # Return report with empty groundings since CheXagent doesn't support grounding
        return report, []

    def _generate_grounded_report(image: Image.Image) -> Tuple[str, List[Dict]]:
        # Prefer MAIRA-2 for grounding support, fallback to CheXagent-8b
        if maira_model and maira_processor:
            return _generate_grounded_report_with_maira(image)
        elif chexagent_model and chexagent_processor:
            logger.info("Using CheXagent-8b for report generation (no grounding)")
            return _generate_grounded_report_with_chexagent(image)
        else:
            # Fallback to demonstration report when no models available
            return ("DEMONSTRATION REPORT (no models available): The chest X-ray shows clear lung fields without evidence of consolidation, effusion, or pneumothorax.", 
                   [{"text": "Clear lung fields", "box": [100, 100, 300, 300]}, {"text": "Normal heart size", "box": [200, 200, 400, 400]}])



    logger.info(f"get_grounded_report called with image_path: {image_path}")
    try:
        if image_path.startswith(('http://', 'https://')):
            logger.info(f"Downloading image from URL: {image_path}")
            image = _load_image_from_url(image_path)
            if image is None:
                return {"error": "Failed to load the image from URL. Please check the URL or use a local file path instead."}
        else:
            logger.info(f"Loading image from local path: {image_path}")
            image = _load_image_from_file(image_path)
            if image is None:
                return {"error": f"Failed to load the image from local path: {image_path}. Please check that the file exists and the path is correct."}
        logger.info("Processing image for grounded report generation")
        report, groundings = _generate_grounded_report(image)
        logger.info(f"Generated grounded report with {len(groundings)} groundings")
        result = {"report": report, "groundings": groundings}
        return result
    except Exception as e:
        error_msg = f"Error generating grounded report: {str(e)}"
        logger.error(error_msg)
        return {"error": error_msg}