"""VQA Tool using CheXagent-8b model for chest X-rays."""

import torch
import logging
import io
import json
from PIL import Image
from typing import Dict, Any
from langchain_core.tools import tool

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Global cached model components (lazy loaded once)
_model = None
_processor = None
_generation_config = None
_device = "cuda" if torch.cuda.is_available() else "cpu"
_dtype = torch.float16 if torch.cuda.is_available() else torch.float32


def _load_image(image_path: str) -> Image.Image:
    """Load image from local path or URL."""
    try:
        if image_path.startswith("http"):
            import requests
            response = requests.get(image_path)
            response.raise_for_status()
            image = Image.open(io.BytesIO(response.content)).convert("RGB")
        else:
            image = Image.open(image_path).convert("RGB")
        return image
    except Exception as e:
        raise ValueError(f"Failed to load image: {e}")


def _format_prompt(question: str) -> str:
    """Format the question according to CheXagent's expected input format."""
    return f"USER: <s>{question} ASSISTANT: <s>"


def _generate_answer(image: Image.Image, question: str, model, processor, generation_config, device, dtype) -> str:
    """Generate VQA answer using the CheXagent-8b model or other."""
    try:
        prompt = _format_prompt(question)
        inputs = processor(images=[image], text=prompt, return_tensors="pt").to(device=device, dtype=dtype)
        with torch.no_grad():
            output = model.generate(**inputs, generation_config=generation_config)[0]
        response = processor.tokenizer.decode(output, skip_special_tokens=True)
        if "ASSISTANT:" in response:
            answer = response.split("ASSISTANT:")[-1].replace("<s>", "").replace("</s>", "").strip()
        else:
            answer = response.strip()
        return answer
    except Exception as e:
        raise RuntimeError(f"Error generating answer: {e}")


# main langgraph parameter loading. No @tool here since we create a wrapper in aura_agent
def chexagent_vqa(image_path: str, question: str, model, processor, generation_config, device, dtype) -> Dict[str, Any]:
    """
    LangGraph Tool function: Answer visual questions about chest X-rays.

    Args:
        image_path (str): Path or URL to the chest X-ray image.
        question (str): Clinical or anatomical question to ask about the image.
        model, processor, generation_config, device, dtype: CheXagent-8b components

    Returns:
        dict: Contains question, answer, model info, and status.
    """
    logger.info(f"[chexagent_vqa] CALLED: question={question}, image_path={image_path}")
    try:
        logger.info(f"Running CheXagent VQA with question: {question}")
        image = _load_image(image_path)
        answer = _generate_answer(image, question, model, processor, generation_config, device, dtype)
        print("chexagent_vqa tool called")
        return {
            "question": question,
            "answer": answer,
            "image_path": image_path,
            "model": str(model), 
            "status": "success"
        }
    except Exception as e:
        logger.error(f"VQA error: {e}")
        return {
            "question": question,
            "answer": f"Error: {str(e)}",
            "image_path": image_path,
            "model": str(model),
            "status": "error"
        }
