""" AURA Agent for Medical Image Analysis """
# import setup_cache_env
from tools import (
    chexagent_vqa,  # v2 tool (function, decorated with @tool)
    generate_cxr_report,  # v2 tool (function, decorated with @tool)
    session_manager_node,  # v2 function for LangGraph
    generate_difference_map,
    get_grounded_report,
    ground_cxr_findings,
    overlay_findings,
    generate_prism_edit,
    generate_counterfactual,
    detect_pathologies,
    segment_with_medsam,
    get_anatomical_mask,
)
from tools.chexagent_vqa_tool_v2 import chexagent_vqa as chexagent_vqa_base
from langchain_core.tools import tool
from functools import partial
from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor
from langchain_openai.chat_models import ChatOpenAI
import logging
import base64
from langsmith import traceable
from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig
from transformers import pipeline
import yaml
import logging
import yaml
import os
import torch
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os

############################################################################

load_dotenv()

# Set threading environment variables to prevent BLIS conflicts
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1" 
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# define logger first
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")

# Disable LangSmith tracing completely to prevent version parsing issues
# This prevents "invalid literal for int() with base 10: '0+computecanada'" errors
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_TRACING"] = "false" 
os.environ["LANGSMITH_TRACING"] = "false"
logger.info("Disabled all LangChain/LangSmith tracing to prevent version parsing conflicts")

# Try to import pretty_print_messages for better formatting
try:
    from tools.printing import pretty_print_messages
    HAS_PRETTY_PRINT = True
except ImportError:
    HAS_PRETTY_PRINT = False
    logger.warning("pretty_print_messages not available, using basic formatting")

############################################################################

# wrapper to create chexagent_vqa tool with model params 
def make_chexagent_vqa_tool(model, processor, generation_config, device, dtype):
    @tool
    def chexagent_vqa(image_path: str, question: str):
        """
        Visual Question Answering on chest X-ray images using CheXagent-8b.
        Args:
            image_path (str): Path to the chest X-ray image.
            question (str): Clinical or anatomical question to ask about the image.
        Returns:
            dict: Contains question, answer, model info, and status.
        """
        logger.info(f"[DEBUG] chexagent_vqa called with model_type={type(model)}, processor_type={type(processor)}, generation_config_type={type(generation_config)}, device={device}, dtype={dtype}")
        return chexagent_vqa_base(
            image_path=image_path,
            question=question,
            model=model,
            processor=processor,
            generation_config=generation_config,
            device=device,
            dtype=dtype,
        )
    return chexagent_vqa

# Core report generation logic extracted from the decorated tool
def _generate_report_core(image_path: str, model, processor) -> str:
    """Core report generation logic without LangChain tool decoration."""
    if not model or not processor:
        return (
            "DEMONSTRATION REPORT (no actual model): "
        )
    try:
        from tools.generate_cxr_report_tool_v2 import load_cxr_image
        image = load_cxr_image(image_path)
        
        # Use CheXagent-8b style processing
        processed_inputs = processor.format_and_preprocess_reporting_input(
            current_frontal=image,
            current_lateral=None,
            prior_frontal=None,
            prior_report=None,
            indication="",
            technique="",
            comparison="",
            return_tensors="pt",
            get_grounding=False
        )
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if hasattr(processed_inputs, "to"):
            processed_inputs = processed_inputs.to(device)
        else:
            for key in processed_inputs:
                if torch.is_tensor(processed_inputs[key]):
                    processed_inputs[key] = processed_inputs[key].to(device)
        
        with torch.no_grad():
            output_decoding = model.generate(
                **processed_inputs,
                max_new_tokens=300,
                use_cache=True
            )
        
        prompt_length = processed_inputs["input_ids"].shape[-1]
        decoded_text = processor.decode(output_decoding[0][prompt_length:], skip_special_tokens=True)
        decoded_text = decoded_text.lstrip()
        
        if not decoded_text or not decoded_text.strip():
            return "ERROR: No Decoded Text Generated."
        
        try:
            prediction = processor.convert_output_to_plaintext_or_grounded_sequence(decoded_text)
            
            if prediction is None:
                return decoded_text
            elif isinstance(prediction, str):
                result = prediction.strip() if prediction.strip() else decoded_text
                return result
            elif isinstance(prediction, list) and len(prediction) > 0:
                text_parts = []
                for item in prediction:
                    if isinstance(item, str):
                        text_parts.append(item)
                    elif isinstance(item, tuple) and len(item) >= 1:
                        text_parts.append(str(item[0]))
                result = " ".join(text_parts).strip()
                final_result = result if result else decoded_text
                return final_result
            else:
                return decoded_text
                
        except Exception:
            return decoded_text
    except Exception as e:
        return f"Error processing image with CheXagent-8b: {str(e)}"

# TODO - Maira logic removed, only CheXagent-8b used for report generation. Maira was giving me issues
# wrapper to create report generation tool with model params (works with MAIRA or CheXagent)
def make_report_generation_tool(model, processor, model_name="MAIRA-2"):
    @tool
    def generate_report(image_path: str):
        """
        Generate a radiology report for a chest X-ray image using the specified model (MAIRA-2 or CheXagent-8b).
        Args:
            image_path (str): Path to the chest X-ray image.
        Returns:
            dict: Generated report and related information.
        """
        logger.info(f"[DEBUG] generate_report called with model_type={type(model)}, processor_type={type(processor)}, model_name={model_name}")
        # Call the core report generation logic directly
        result = _generate_report_core(image_path, model, processor)
        return {
            "report": result,
            "model_used": model_name,
            "image_path": image_path
        }
    return generate_report

############################################################################

class AURAAgent:
    def __init__(self, model_id: str = None):
        self.name = "aura_medical_agent"
        self.description = "AURA: A Multi-Modal Medical Agent for Understanding, Reasoning & Annotation."
        if not model_id:
            model_id = "gpt-4.1" 
        self.model_id = model_id
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        if not self.openai_api_key:
            logger.error(
                "No OPENAI_API_KEY found in environment. Please set it for OpenAI API access."
            )
            raise RuntimeError("OPENAI_API_KEY is required for OpenAI model usage.")
        self.text_chat_model = ChatOpenAI(
            model=self.model_id,
            api_key=self.openai_api_key,
        )
        logger.info(
            f"Initialized Visual Explainability Agent with LangChain OpenAI model: {model_id}"
        )
        self.prompt_config = self._load_prompt_config()
        session_tool = session_manager_node  # v2 function for LangGraph
        # Note: report_tool will be created later with MAIRA model parameters
        tools_list = [session_tool]
        self.tools = tools_list

        # No MAIRA model loading - using CheXagent-8b exclusively for report generation
        # TODO: Uncomment below to enable MAIRA-2 for visual grounding support
        # logger.info("MAIRA model loading disabled - using CheXagent-8b for all report generation")
        # self.maira_model = None
        # self.maira_processor = None
        
        # Uncomment below to enable MAIRA-2 loading:
        # try:
        #     logger.info("Loading MAIRA-2 model for grounded report generation...")
        #     from transformers import AutoTokenizer, AutoModelForCausalLM
        #     self.maira_processor = AutoTokenizer.from_pretrained("microsoft/MAIRA-2", trust_remote_code=True)
        #     self.maira_model = AutoModelForCausalLM.from_pretrained("microsoft/MAIRA-2", trust_remote_code=True, torch_dtype=torch.float16).cuda()
        #     logger.info("MAIRA-2 model loaded successfully")
        # except Exception as e:
        #     logger.error(f"Error loading MAIRA-2 model: {e}")
        #     self.maira_model = None
        #     self.maira_processor = None
            
        # Load CheXagent-8b model, processor, and generation config FIRST
        try:
            self.chexagent_device = "cuda" if torch.cuda.is_available() else "cpu"
            self.chexagent_dtype = (
                torch.float16 if torch.cuda.is_available() else torch.float32
            )
            logger.info(f"[DEBUG] Attempting to load CheXagent-8b model on device: {self.chexagent_device}, dtype: {self.chexagent_dtype}")
            self.chexagent_processor = AutoProcessor.from_pretrained(
                "StanfordAIMI/CheXagent-8b", trust_remote_code=True
            )
            logger.info(f"[DEBUG] CheXagent processor loaded: {type(self.chexagent_processor)}")
            self.chexagent_generation_config = GenerationConfig.from_pretrained(
                "StanfordAIMI/CheXagent-8b"
            )
            logger.info(f"[DEBUG] CheXagent generation config loaded: {type(self.chexagent_generation_config)}")
            self.chexagent_model = AutoModelForCausalLM.from_pretrained(
                "StanfordAIMI/CheXagent-8b",
                torch_dtype=self.chexagent_dtype,
                trust_remote_code=True,
            ).to(device=self.chexagent_device, dtype=self.chexagent_dtype)
            logger.info(f"[DEBUG] CheXagent model loaded: {type(self.chexagent_model)}")
        except Exception as e:
            logger.error(f"Error loading CheXagent-8b model: {e}")
            self.chexagent_model = None
            self.chexagent_processor = None
            self.chexagent_generation_config = None
        logger.info(f"[DEBUG] CheXagent model: {self.chexagent_model}")
        logger.info(f"[DEBUG] CheXagent processor: {self.chexagent_processor}")
        logger.info(f"[DEBUG] CheXagent generation config: {self.chexagent_generation_config}")

        ############################################################################
        # Create CheXagent-powered report generation tool (after model loading)
        @tool
        def generate_cxr_report_with_chexagent(image_path: str, prompt_yaml_path: str = "agent_prompts_v2.yaml"):
            """Generates a detailed radiological report from a chest X-ray image using CheXagent-8b model."""
            from tools.generate_cxr_report_tool_v2 import generate_cxr_report as generate_cxr_report_base
            return generate_cxr_report_base.invoke({
                "image_path": image_path, 
                "model": self.chexagent_model, 
                "processor": self.chexagent_processor,
                "generation_config": self.chexagent_generation_config,
                "device": self.chexagent_device,
                "dtype": self.chexagent_dtype,
                "prompt_yaml_path": prompt_yaml_path
            })
        
        self.generate_cxr_report_with_chexagent = generate_cxr_report_with_chexagent
        self.report_tool_chexagent = generate_cxr_report_with_chexagent  # Use CheXagent as main report tool
        ############################################################################
        # Load prompts
        prompts_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "agent_prompts_v2.yaml")
        with open(prompts_path, "r") as f:
            all_prompts = yaml.safe_load(f)
        v2_prompts = all_prompts.get("aura_agent_v2", {})
        vqa_prompt = v2_prompts.get("vqa_agent_prompt")
        report_prompt = v2_prompts.get(
            "report_agent_prompt")
        supervisor_prompt = v2_prompts.get("supervisor_prompt")
        ground_cxr_findings_prompt = all_prompts.get("ground_cxr_findings_tool", {}).get("prompt")
        anatomical_segmentation_prompt = v2_prompts.get("anatomical_segmentation_tool", {}).get(
                    "system_prompt", ""
                )
        overlay_findings_prompt =   v2_prompts.get("overlay_findings_tool", {}).get(
                    "system_prompt", ""
                )
        prism_prompt = v2_prompts.get("prism_tool", {}).get("system_prompt", "")
        session_manager_prompt = v2_prompts.get("session_manager_tool", {}).get(
                    "system_prompt", ""
                )
        vqa_prompt = v2_prompts.get("chexagent_vqa_tool", {}).get(
                    "system_prompt", ""
                )
        radedit_prompt = (
                    "You are a RadEdit Counterfactual Agent. Your job is to generate counterfactual versions of chest X-rays by editing specific regions based on a prompt, visualizing how the image would look with or without certain findings. "
                    "Always use the `generate_counterfactual` tool to perform the image editing, and always return the path to the generated counterfactual image in your output."
                )
        load_image_prompt = v2_prompts.get("load_image", {}).get("system_prompt", "")
        medsam_prompt = v2_prompts.get("medsam_segmentation_tool", {}).get(
                    "system_prompt", ""
                )
        torchxrayvision_prompt = v2_prompts.get("torchxrayvision_tool", {}).get(
                    "system_prompt", ""
                )
        ############################################################################
        # Create VQA agent 
        try:
            vqa_tool = make_chexagent_vqa_tool(
                self.chexagent_model,
                self.chexagent_processor,
                self.chexagent_generation_config,
                self.chexagent_device,
                self.chexagent_dtype,
            )
            self.vqa_tool = vqa_tool
            
            vqa_agent = create_react_agent(
                model=self.text_chat_model,
                tools=[vqa_tool],
                prompt=vqa_prompt,
                name="vqa_agent",
            )
            ############################################################################
            # Use CheXagent for reporting
            report_tool = self.generate_cxr_report_with_chexagent if self.chexagent_model else generate_cxr_report
            self.reporting_agent = create_react_agent(
                model=self.text_chat_model,
                tools=[report_tool],
                prompt=report_prompt,
                name="report_agent",
            )
            ############################################################################
            anatomical_segmentation_agent = create_react_agent(
                model=self.text_chat_model,
                tools=[get_anatomical_mask],
                prompt=anatomical_segmentation_prompt,
                name="anatomical_segmentation_agent",
            )
            ############################################################################
            difference_map_agent = create_react_agent(
                model=self.text_chat_model,
                tools=[generate_difference_map],
                prompt=v2_prompts.get("difference_map_tool", {}).get(
                    "system_prompt", ""
                ),
                name="difference_map_agent",
            )
            ############################################################################
            # Create CheXagent-powered grounded report tool (prefers MAIRA if available)
            @tool
            def get_grounded_report_with_chexagent(image_path: str):
                """Generates a detailed radiological report from a chest X-ray image with visual grounding using MAIRA-2 or CheXagent-8b. MAIRA-2 supports visual grounding, CheXagent-8b does not."""
                from tools.get_grounded_report_tool_v2 import get_grounded_report as get_grounded_report_base
                return get_grounded_report_base.invoke({
                    "image_path": image_path,
                    "maira_model": self.maira_model,
                    "maira_processor": self.maira_processor,
                    "chexagent_model": self.chexagent_model,
                    "chexagent_processor": self.chexagent_processor,
                    "chexagent_generation_config": self.chexagent_generation_config,
                    "chexagent_device": self.chexagent_device,
                    "chexagent_dtype": self.chexagent_dtype
                })
            
            # Note: Visual grounding not available as CheXagent doesn't support it and MAIRA is removed
            @tool  
            def ground_cxr_findings_unavailable(image_path: str, report: str):
                """Visual grounding is not available as CheXagent-8b doesn't support bounding box generation."""
                return {
                    "error": "Visual grounding not supported", 
                    "message": "CheXagent-8b does not support bounding box generation. Only report generation is available.",
                    "groundings": []
                }
            
            get_grounded_report_agent = create_react_agent(
                model=self.text_chat_model,
                tools=[get_grounded_report_with_chexagent],
                prompt=v2_prompts.get("get_grounded_report_tool", {}).get(
                    "system_prompt", ""
                ),
                name="get_grounded_report_agent",
            )
            self.grounded_report_agent = get_grounded_report_agent
            # Agent for visual grounding (unavailable with CheXagent)
            ground_cxr_findings_agent = create_react_agent(
                model=self.text_chat_model,
                tools=[ground_cxr_findings_unavailable],
                prompt=ground_cxr_findings_prompt,
                name="ground_cxr_findings_agent",
            )
            ############################################################################
            overlay_findings_agent = create_react_agent(
                model=self.text_chat_model,
                tools=[overlay_findings],
                prompt=overlay_findings_prompt,
                name="overlay_findings_agent",
            )
            ############################################################################
            prism_agent = create_react_agent(
                model=self.text_chat_model,
                tools=[generate_prism_edit],
                prompt=prism_prompt,
                name="prism_agent",
            )
            ############################################################################
            radedit_agent = create_react_agent(
                model=self.text_chat_model,
                tools=[generate_counterfactual],
                prompt=radedit_prompt,
                name="radedit_agent",
            )
            ############################################################################
            session_manager_agent = create_react_agent(
                model=self.text_chat_model,
                tools=[session_manager_node],
                prompt=session_manager_prompt, 
                name="session_manager_agent",
            )
            ############################################################################
            torchxrayvision_agent = create_react_agent(
                model=self.text_chat_model,
                tools=[detect_pathologies],
                prompt=torchxrayvision_prompt,
                name="torchxrayvision_agent",
            )
            ############################################################################
            medsam_segmentation_agent = create_react_agent(
                model=self.text_chat_model,
                tools=[segment_with_medsam],
                prompt=medsam_prompt, 
                name="medsam_segmentation_agent",
            )
            ############################################################################
            load_image_agent = create_react_agent(
                model=self.text_chat_model,
                tools=[],
                prompt=load_image_prompt,
                name="load_image_agent",
            )
            ############################################################################
            chexagent_vqa_agent = create_react_agent(
                model=self.text_chat_model,
                tools=[chexagent_vqa],
                prompt=vqa_prompt,
                name="chexagent_vqa_agent",
            )
            ############################################################################
            # Create supervisor using create_supervisor approach with system prompt from templates
            self.agent = create_supervisor(
                model=self.text_chat_model,
                agents=[
                    vqa_agent,
                    self.reporting_agent,
                    anatomical_segmentation_agent,
                    difference_map_agent,
                    get_grounded_report_agent,
                    ground_cxr_findings_agent,
                    overlay_findings_agent,
                    prism_agent,
                    radedit_agent,
                    session_manager_agent,
                    torchxrayvision_agent,
                    medsam_segmentation_agent,
                    load_image_agent,
                    chexagent_vqa_agent,
                ],
                prompt=supervisor_prompt,
                add_handoff_back_messages=True,
                output_mode="full_history", # "full_history" or "last_message"
            ).compile()
        except Exception as e:
            logger.error(f"Failed to initialize Visual Explainability Agent: {e}")
            raise
    ############################################################################
    def _load_prompt_config(self):
        try:
            prompt_file = "prompt.yml"
            if os.path.exists(prompt_file):
                with open(prompt_file, "r") as f:
                    config = yaml.safe_load(f)
                logger.info("Loaded specialized visual explainability prompt")
                return config
            else:
                logger.warning(
                    f"Prompt file {prompt_file} not found, using default prompt"
                )
                return {}
        except Exception as e:
            logger.error(f"Error loading prompt config: {e}")
            return {}

    def _get_system_prompt(self):
        if self.prompt_config and "system_prompt" in self.prompt_config:
            return self.prompt_config["system_prompt"]
        return (
            "You are VisualExplainabilityAnalyst, an advanced AI radiologist specializing in comprehensive "
            "visual explainability for chest X-ray images. You combine counterfactual generation, visual question "
            "answering, parameter optimization, and demographic analysis to provide deep insights into medical imaging."
        )

    def _get_mime_type(self, image_path: str) -> str:
        """Return the correct mime type for a given image file path."""
        ext = os.path.splitext(image_path)[1].lower()
        if ext == ".png":
            return "image/png"
        elif ext in [".jpg", ".jpeg"]:
            return "image/jpeg"
        elif ext == ".gif":
            return "image/gif"
        elif ext == ".webp":
            return "image/webp"
        else:
            return "application/octet-stream"

    def _prepare_message_content(
        self, user_message: str, image_path: str, image_b64: str
    ) -> list:
        """Prepare message content for the agent."""
        message_content = []

        # Add text content
        if user_message:
            message_content.append({"type": "text", "text": user_message})
        elif image_path:
            message_content.append(
                {
                    "type": "text",
                    "text": f"Analyze this chest X-ray image located at: {image_path}",
                }
            )

        # Add image content if provided
        if image_b64:
            mime_type = self._get_mime_type(image_path) if image_path else "image/jpeg"
            message_content.append(
                {
                    "type": "image",
                    "source_type": "base64",
                    "mime_type": mime_type,
                    "data": image_b64,
                }
            )

        return (
            message_content if message_content else [{"type": "text", "text": "Hello"}]
        )

    def _prepare_config(self, thread_id: str, run_id: str, case_metadata: dict) -> dict:
        """Prepare configuration for the agent."""
        if thread_id or run_id or case_metadata:
            return {
                "configurable": {
                    "thread_id": thread_id,
                    "run_id": run_id,
                    "case_metadata": case_metadata,
                }
            }
        return {}

    def _process_stream_chunk(self, chunk) -> str:
        """Process a single chunk from the streaming response."""
        try:
            if HAS_PRETTY_PRINT:
                return pretty_print_messages(chunk, last_message=True)
            elif hasattr(chunk, "content") and chunk.content:
                return str(chunk.content)
            elif isinstance(chunk, dict) and "content" in chunk:
                return str(chunk["content"])
            else:
                return str(chunk)
        except Exception as chunk_error:
            logger.warning(f"Error processing chunk: {chunk_error}")
            return ""
    ############################################################################
    def _llm_route(self, user_message: str) -> str:
        """Use GPT to decide which agent to route to based on the user message."""
        if not user_message:
            return "default"
        routing_prompt = (
            "You are a routing assistant for a medical AI system. "
            "Given a user question, decide which agent should handle it. "
            "Possible agents: "
            "'vqa' (for visual question answering), "
            "'report' (for generating findings reports), "
            "'grounded_report' (for generating reports with visual grounding/bounding boxes), "
            "'pathology_detection' (for detecting diseases/pathologies using TorchXRayVision), "
            "'medsam_segmentation' (for segmenting specific regions using bounding boxes with MedSAM), "
            "'anatomical_segmentation' (for segmenting anatomical structures like lungs, heart with PSPNet), "
            "'counterfactual' (for generating counterfactual images by adding/removing pathologies using RadEdit or PRISM), "
            "'difference_map' (for generating difference maps between two chest X-ray images to highlight changes), "
            "or 'default' (for other cases). "
            "Reply with only one word: vqa, report, grounded_report, pathology_detection, medsam_segmentation, anatomical_segmentation, counterfactual, difference_map, or default.\n\n"
            f"User question: {user_message}\n"
            "Agent:"
        )
        response = self.text_chat_model.invoke([{"role": "user", "content": routing_prompt}])
        route = response.content.strip().lower()
        # Accept partial matches and common variants
        if "vqa" in route:
            return "vqa"
        if "grounded_report" in route or "grounded" in route:
            return "grounded_report"
        if "report" in route:
            return "report"
        if "pathology_detection" in route or "pathology" in route or "detection" in route or "detect" in route:
            return "pathology_detection"
        if "medsam_segmentation" in route or "medsam" in route or ("segment" in route and ("bounding" in route or "bbox" in route or "coordinates" in route)):
            return "medsam_segmentation"
        if "anatomical_segmentation" in route or "anatomical" in route or ("segment" in route and ("lung" in route or "heart" in route or "anatomy" in route)):
            return "anatomical_segmentation"
        if "counterfactual" in route or ("edit" in route and ("image" in route or "pathology" in route)) or "radedit" in route or "prism" in route or ("remove" in route and ("pathology" in route or "finding" in route)) or ("add" in route and ("pathology" in route or "finding" in route)):
            return "counterfactual"
        if "difference_map" in route or ("difference" in route and ("map" in route or "image" in route)) or ("compare" in route and ("image" in route or "xray" in route)) or ("change" in route and ("detect" in route or "highlight" in route)):
            return "difference_map"
        if "default" in route:
            return "default"
        # fallback
        return "default"
    ############################################################################
    @traceable
    def run_chat(
        self,
        user_message: str = None,
        image_path: str = None,
        image_b64: str = None,
        thread_id: str = None,
        run_id: str = None,
        case_metadata: dict = None,
        report_backend: str = "", #chexagent  # TODO: allow backend selection
    ) -> dict:
        """Run chat with the agent supporting streaming and multi-modal input. Returns dict with text and image if available."""
        try:
            logger.info(
                f"[AURAAgent.run_chat] ENTRY: user_message={user_message[:100] if user_message else 'Image analysis request'}, image_path={image_path}, thread_id={thread_id}"
            )
            # --- LLM-BASED ROUTING LOGIC ---
            if user_message and image_path:
                route = self._llm_route(user_message)
                logger.info(f"[AURAAgent.run_chat] LLM-based routing decision: {route}")
                if route == "vqa":
                    vqa_result = self.vqa_tool.invoke({"image_path": image_path, "question": user_message})
                    # Wrap VQA result to always include 'text' key (use 'answer' if present)
                    if isinstance(vqa_result, dict) and "answer" in vqa_result:
                        vqa_result_wrapped = {"text": vqa_result["answer"], **vqa_result}
                        return {**vqa_result_wrapped, "route": route, "model": "CheXagent-8b"}
                    return {"text": str(vqa_result), "route": route, "model": "CheXagent-8b", **(vqa_result if isinstance(vqa_result, dict) else {})}
                elif route == "grounded_report":
                    # Use grounded report agent directly
                    logger.info("[AURAAgent.run_chat] Using grounded report generation.")
                    try:
                        result = self.grounded_report_agent.invoke({
                            "messages": [{"role": "user", "content": f"Generate a grounded radiology report with visual annotations for the chest X-ray at: {image_path}"}]
                        })
                        if isinstance(result, dict) and "messages" in result and isinstance(result["messages"], list) and len(result["messages"]) > 0:
                            last_msg = result["messages"][-1]
                            if hasattr(last_msg, "content"):
                                content = last_msg.content
                            elif isinstance(last_msg, dict) and "content" in last_msg:
                                content = last_msg["content"]
                            else:
                                content = str(last_msg)
                            
                            # Try to parse if it's a grounded report with groundings
                            if isinstance(content, dict):
                                return {
                                    "text": content.get("report", str(content)),
                                    "answer": content.get("report", str(content)),
                                    "groundings": content.get("groundings", []),
                                    "model": "CheXagent-8b",
                                    "route": route,
                                    "image_path": image_path
                                }
                            else:
                                return {
                                    "text": str(content),
                                    "answer": str(content),
                                    "groundings": [],
                                    "model": "CheXagent-8b",
                                    "route": route,
                                    "image_path": image_path
                                }
                        return {
                            "text": str(result),
                            "answer": str(result),
                            "groundings": [],
                            "model": "CheXagent-8b",
                            "route": route,
                            "image_path": image_path
                        }
                    except Exception as e:
                        logger.error(f"Error in grounded report generation: {e}")
                        return {
                            "text": f"Error generating grounded report: {str(e)}",
                            "answer": f"Error generating grounded report: {str(e)}",
                            "groundings": [],
                            "model": "error",
                            "route": route,
                            "image_path": image_path
                        }
                elif route == "report":
                    # Use CheXagent-8b model for report generation
                    logger.info("[AURAAgent.run_chat] Using CheXagent-8b model for report generation.")
                    if self.report_tool_chexagent:
                        # Direct tool invocation for CheXagent-8b
                        report_result = self.report_tool_chexagent.invoke({"image_path": image_path})
                        if isinstance(report_result, dict):
                            report_text = report_result.get("report", str(report_result))
                            model_used = report_result.get("model_used", "CheXagent-8b")
                            return {
                                "text": report_text, 
                                "answer": report_text,
                                "model": model_used,
                                "route": route, 
                                "image_path": image_path
                            }
                        else:
                            return {
                                "text": str(report_result), 
                                "answer": str(report_result),
                                "model": "CheXagent-8b",
                                "route": route, 
                                "image_path": image_path
                            }
                    else:
                        # Fallback: use reporting agent
                        result = self.reporting_agent.invoke({
                            "messages": [{"role": "user", "content": f"Generate a detailed radiology report for the chest X-ray at: {image_path}"}]
                        })
                        if isinstance(result, dict) and "messages" in result and isinstance(result["messages"], list) and len(result["messages"]) > 0:
                            last_msg = result["messages"][-1]
                            if hasattr(last_msg, "content"):
                                text = last_msg.content
                            elif isinstance(last_msg, dict) and "content" in last_msg:
                                text = last_msg["content"]
                            else:
                                text = str(last_msg)
                            return {"text": text, "answer": text, "model": "fallback", "route": route, "image_path": image_path}
                        return {"text": str(result), "answer": str(result), "model": "fallback", "route": route, "image_path": image_path}
                elif route == "pathology_detection":
                    # Use TorchXRayVision for pathology detection
                    logger.info("[AURAAgent.run_chat] Using TorchXRayVision for pathology detection.")
                    try:
                        detection_result = detect_pathologies.invoke({"image_path": image_path})
                        return {
                            "text": f"Pathology detection completed. Found {len(detection_result.get('positive_pathologies', []))} positive pathologies above threshold.",
                            "answer": detection_result,
                            "model": "TorchXRayVision-DenseNet121",
                            "route": route,
                            "image_path": image_path,
                            "pathologies": detection_result
                        }
                    except Exception as e:
                        logger.error(f"Error in pathology detection: {e}")
                        return {
                            "text": f"Error in pathology detection: {str(e)}",
                            "answer": f"Error in pathology detection: {str(e)}",
                            "model": "error",
                            "route": route,
                            "image_path": image_path
                        }
                elif route == "medsam_segmentation":
                    # Use MedSAM for segmentation with bounding boxes
                    logger.info("[AURAAgent.run_chat] Using MedSAM for segmentation.")
                    try:
                        # Extract bounding boxes from user message if present, otherwise use default
                        import re
                        bbox_pattern = r'\[([\d\.,\s]+)\]'
                        matches = re.findall(bbox_pattern, user_message)
                        if matches:
                            bounding_boxes = []
                            for match in matches:
                                coords = [float(x.strip()) for x in match.split(',')]
                                if len(coords) == 4:
                                    bounding_boxes.append(coords)
                        else:
                            # Default bounding boxes for lung regions
                            bounding_boxes = [[0, 0, 0, 0], [0, 0, 0, 0]]
                        
                        # Create output directory and path for saving masks
                        import datetime
                        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                        output_dir = "statics/output_segmentations"
                        os.makedirs(output_dir, exist_ok=True)
                        img_name = os.path.splitext(os.path.basename(image_path))[0] if image_path else "image"
                        output_path = os.path.join(output_dir, f"medsam_combined_mask_{img_name}_{timestamp}.png")
                        
                        segmentation_result = segment_with_medsam.invoke({
                            "image_path": image_path,
                            "bounding_boxes": bounding_boxes,
                            "output_path": output_path
                        })
                        return {
                            "text": f"MedSAM segmentation completed. Processed {len(bounding_boxes)} regions.",
                            "answer": segmentation_result,
                            "model": "MedSAM-ViT-Base",
                            "route": route,
                            "image_path": image_path,
                            "segmentation": segmentation_result
                        }
                    except Exception as e:
                        logger.error(f"Error in MedSAM segmentation: {e}")
                        return {
                            "text": f"Error in MedSAM segmentation: {str(e)}",
                            "answer": f"Error in MedSAM segmentation: {str(e)}",
                            "model": "error",
                            "route": route,
                            "image_path": image_path
                        }
                elif route == "anatomical_segmentation":
                    # Use PSPNet for anatomical segmentation
                    logger.info("[AURAAgent.run_chat] Using PSPNet for anatomical segmentation.")
                    try:
                        # Create output directory and path for saving masks
                        import datetime
                        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                        output_dir = "statics/output_segmentations"
                        os.makedirs(output_dir, exist_ok=True)
                        img_name = os.path.splitext(os.path.basename(image_path))[0] if image_path else "image"
                        output_path = os.path.join(output_dir, f"anatomical_mask_{img_name}_{timestamp}.png")
                        
                        logger.info(f"[DEBUG] Anatomical segmentation - output_path: {output_path}")
                        logger.info(f"[DEBUG] Anatomical segmentation - output_dir exists: {os.path.exists(output_dir)}")
                        
                        anatomical_result = get_anatomical_mask.invoke({
                            "image_path": image_path,
                            "user_prompt": user_message,
                            "output_path": output_path
                        })
                        
                        logger.info(f"[DEBUG] Anatomical segmentation result: {type(anatomical_result)}")
                        logger.info(f"[DEBUG] Mask path in result: {anatomical_result.get('mask_path', 'NOT_FOUND')}")
                        logger.info(f"[DEBUG] Output file exists: {os.path.exists(output_path) if output_path else 'NO_PATH'}")
                        
                        return {
                            "text": f"Anatomical segmentation completed. Segmented regions: {anatomical_result.get('target_regions', [])}",
                            "answer": anatomical_result,
                            "model": "PSPNet-TorchXRayVision",
                            "route": route,
                            "image_path": image_path,
                            "anatomical_mask": anatomical_result
                        }
                    except Exception as e:
                        logger.error(f"Error in anatomical segmentation: {e}")
                        return {
                            "text": f"Error in anatomical segmentation: {str(e)}",
                            "answer": f"Error in anatomical segmentation: {str(e)}",
                            "model": "error",
                            "route": route,
                            "image_path": image_path
                        }
                elif route == "counterfactual":
                    # Use RadEdit or PRISM for counterfactual image generation
                    logger.info("[AURAAgent.run_chat] Using counterfactual editing (RadEdit/PRISM).")
                    try:
                        # Determine which tool to use based on prompt keywords
                        use_prism = any(keyword in user_message.lower() for keyword in ["prism", "precise", "medical editing"])
                        
                        if use_prism:
                            # Use PRISM for precise medical editing
                            logger.info("Using PRISM for counterfactual editing")
                            counterfactual_result = generate_prism_edit.invoke({
                                "image_path": image_path,
                                "prompt": user_message
                            })
                            tool_name = "PRISM"
                        else:
                            # Use RadEdit for general counterfactual generation
                            logger.info("Using RadEdit for counterfactual editing")
                            counterfactual_result = generate_counterfactual.invoke({
                                "image_path": image_path,
                                "prompt": user_message
                            })
                            tool_name = "RadEdit"
                        
                        success = counterfactual_result.get('success', True) if isinstance(counterfactual_result, dict) else True
                        output_path = counterfactual_result.get('counterfactual_image_path') or counterfactual_result.get('output_path')
                        
                        return {
                            "text": f"Counterfactual editing completed using {tool_name}. {'Successfully generated' if success else 'Failed to generate'} counterfactual image.",
                            "answer": counterfactual_result,
                            "model": tool_name,
                            "route": route,
                            "image_path": image_path,
                            "counterfactual": counterfactual_result,
                            "success": success,
                            "output_path": output_path
                        }
                    except Exception as e:
                        logger.error(f"Error in counterfactual editing: {e}")
                        return {
                            "text": f"Error in counterfactual editing: {str(e)}",
                            "answer": f"Error in counterfactual editing: {str(e)}",
                            "model": "error",
                            "route": route,
                            "image_path": image_path
                        }
                elif route == "difference_map":
                    # Use difference map tool for comparing two images
                    logger.info("[AURAAgent.run_chat] Using difference map generation.")
                    try:
                        # Extract image paths from user message if present
                        import re
                        # Look for patterns like "compare image1.png with image2.png" or similar
                        image_path_pattern = r'[\w\/\-\.]+\.(png|jpg|jpeg|gif|bmp)'
                        found_images = re.findall(image_path_pattern, user_message)
                        
                        # If we have two images mentioned in text, use them; otherwise use provided image_path as second image
                        if len(found_images) >= 2:
                            image1_path = found_images[0]  # First full image path from text
                            image2_path = found_images[1]  # Second full image path from text
                        else:
                            # Use current image_path as one image, need to extract or ask for second image
                            image2_path = image_path
                            # Try to find another image path in the message
                            if found_images:
                                image1_path = found_images[0]
                            else:
                                # Default fallback - user needs to provide two image paths
                                return {
                                    "text": "Difference map generation requires two image paths. Please specify both images to compare.",
                                    "answer": "Error: Two image paths required for difference map generation.",
                                    "model": "error",
                                    "route": route,
                                    "image_path": image_path
                                }
                        
                        # Create output directory and path for saving difference map
                        import datetime
                        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                        output_dir = "statics/output_difference_maps"
                        os.makedirs(output_dir, exist_ok=True)
                        img1_name = os.path.splitext(os.path.basename(image1_path))[0] if image1_path else "image1"
                        img2_name = os.path.splitext(os.path.basename(image2_path))[0] if image2_path else "image2"
                        output_path = os.path.join(output_dir, f"difference_map_{img1_name}_vs_{img2_name}_{timestamp}.png")
                        
                        difference_result = generate_difference_map.invoke({
                            "original_image_path": image1_path,
                            "counterfactual_image_path": image2_path,
                            "output_path": output_path
                        })
                        
                        return {
                            "text": f"Difference map generation completed. Compared {os.path.basename(image1_path)} with {os.path.basename(image2_path)}.",
                            "answer": difference_result,
                            "model": "DifferenceMap-Tool",
                            "route": route,
                            "image_path": image_path,
                            "difference_map": difference_result,
                            "output_path": output_path
                        }
                    except Exception as e:
                        logger.error(f"Error in difference map generation: {e}")
                        return {
                            "text": f"Error in difference map generation: {str(e)}",
                            "answer": f"Error in difference map generation: {str(e)}",
                            "model": "error",
                            "route": route,
                            "image_path": image_path
                        }
                # Fallback: if route is 'default' but user_message and image_path are present, treat as VQA
                logger.info(f"[AURAAgent.run_chat] No direct tool for route: {route}, falling back to VQA.")
                return self.vqa_tool.invoke({"image_path": image_path, "question": user_message})
            # --- END LLM-BASED ROUTING ---
            # If image_path is provided and image_b64 is not, read and encode the image
            if image_path and not image_b64 and os.path.exists(image_path):
                try:
                    with open(image_path, "rb") as imgf:
                        image_b64 = base64.b64encode(imgf.read()).decode()
                except Exception as e:
                    logger.warning(
                        f"Could not convert image at {image_path} to base64: {e}"
                    )
            # Prepare message content and config
            message_content = self._prepare_message_content(
                user_message, image_path, image_b64
            )
            config = self._prepare_config(thread_id, run_id, case_metadata)
            messages = [{"role": "user", "content": message_content}]
            logger.info(f"[AURAAgent.run_chat] Prepared messages: {messages}")
            logger.info(f"[AURAAgent.run_chat] Config: {config}")
            # No supervisor agent, so just return a default message
            return {"text": "No agent available to process this request.", "image_b64": None, "image_path": None}
        except Exception as e:
            logger.error(f"Error in VisualExpAgent chat: {e}")
            return {"text": f"Error: {str(e)}", "image_b64": None, "image_path": None}

        response = openai.ChatCompletion.create(
            model=self.model_id, messages=messages, api_key=self.openai_api_key
        )
        return response[1]["agent"]["messages"][-1]["content"]

    def analyze_image(self, user_message: str = "", image_path: str = None):
        """Analyze an image using the agent."""
        logger.info(
            f"[AURAAgent.analyze_image] user_message={user_message}, image_path={image_path}"
        )
        image_b64 = None
        try:
            if image_path and os.path.exists(image_path):
                logger.info(f"Image path exists: {image_path}")
                with open(image_path, "rb") as imgf:
                    image_b64 = base64.b64encode(imgf.read()).decode()
            else:
                logger.warning(
                    f"Image path does not exist or no image path provided: {image_path}"
                )

            # Use the prompt if provided, otherwise default to analysis request
            prompt = (
                user_message
                if user_message.strip()
                else "Please analyze the chest X-ray image."
            )
            logger.info(f"Using prompt: {prompt}")

            # Run the chat with the agent
            result = self.agent.run_chat(user_message=prompt, image_b64=image_b64)
            logger.info(f"[AURAAgent.analyze_image] Result: {result}")
            return result
        except Exception as e:
            logger.error(f"Error in analyze_image: {e}")
            return {"text": f"Error: {str(e)}", "image_b64": None, "image_path": None}
