"""
Simple test for AURA Agent routing to segmentation and detection tools
Tests that the router correctly routes to and executes the tools.
"""
import os
import logging
import json
import datetime

# Set threading environment variables before importing transformers/torch
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from agents.aura_agent_v2 import AURAAgent

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Test image
IMAGE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "images", "normal.jpeg")

# Create outputs directory
OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "test_outputs/segmentation_out/")
os.makedirs(OUTPUTS_DIR, exist_ok=True)

def _handle_pil_images(result_dict, test_number, timestamp):
    """Handle PIL Image objects in result dictionary by saving them and replacing with paths"""
    if not isinstance(result_dict, dict):
        return result_dict
    
    # Create a directory for saved masks
    masks_dir = os.path.join(OUTPUTS_DIR, "saved_masks")
    os.makedirs(masks_dir, exist_ok=True)
    
    result_copy = result_dict.copy()
    
    # Handle mask_image field
    if 'mask_image' in result_copy:
        mask_image = result_copy['mask_image']
        if hasattr(mask_image, 'save'):  # Check if it's a PIL Image
            mask_filename = f"test_{test_number}_mask_{timestamp}.png"
            mask_path = os.path.join(masks_dir, mask_filename)
            try:
                mask_image.save(mask_path)
                result_copy['mask_image'] = f"Saved to: {mask_path}"
                result_copy['saved_mask_path'] = mask_path
                logger.info(f"   Saved PIL mask image to: {mask_path}")
            except Exception as e:
                logger.error(f"   Failed to save PIL mask image: {e}")
                result_copy['mask_image'] = f"Failed to save PIL Image: {str(e)}"
    
    # Handle other nested PIL images
    for key, value in result_copy.items():
        if hasattr(value, 'save'):  # Check if it's a PIL Image
            try:
                image_filename = f"test_{test_number}_{key}_{timestamp}.png"
                image_path = os.path.join(masks_dir, image_filename)
                value.save(image_path)
                result_copy[key] = f"Saved to: {image_path}"
                logger.info(f"   Saved PIL image ({key}) to: {image_path}")
            except Exception as e:
                logger.error(f"   Failed to save PIL image ({key}): {e}")
                result_copy[key] = f"Failed to save PIL Image: {str(e)}"
    
    return result_copy

def _handle_null_mask_paths(result_dict):
    """Handle null mask paths in result dictionary"""
    if not isinstance(result_dict, dict):
        return result_dict
    
    # Check for null mask paths and update with warning
    if 'mask_path' in result_dict and result_dict['mask_path'] is None:
        result_dict['mask_path'] = "WARNING: mask_path was null - no output path provided"
    if 'combined_mask_path' in result_dict and result_dict['combined_mask_path'] is None:
        result_dict['combined_mask_path'] = "WARNING: combined_mask_path was null - no output path provided"
    
    # Check individual results for null mask paths
    if 'individual_results' in result_dict and isinstance(result_dict['individual_results'], list):
        for individual in result_dict['individual_results']:
            if isinstance(individual, dict) and 'mask_path' in individual and individual['mask_path'] is None:
                individual['mask_path'] = "WARNING: individual mask_path was null - no output path provided"
    
    return result_dict

def save_model_output(test_number, prompt, expected_route, result, timestamp):
    """Save the generated output for each model"""
    try:
        # Create filename with timestamp and test info
        safe_prompt = "".join(c for c in prompt[:50] if c.isalnum() or c in (' ', '-', '_')).rstrip()
        filename = f"test_{test_number}_{safe_prompt.replace(' ', '_')}_{timestamp}.json"
        filepath = os.path.join(OUTPUTS_DIR, filename)
        
        # Handle PIL Images in the result before serializing
        result_copy = _handle_pil_images(result, test_number, timestamp) if isinstance(result, dict) else result
        result_copy = _handle_null_mask_paths(result_copy)
        
        # Prepare data to save
        output_data = {
            "timestamp": timestamp,
            "test_number": test_number,
            "prompt": prompt,
            "expected_route": expected_route,
            "result": result_copy,
            "image_path": IMAGE_PATH
        }
        
        # Save to JSON file
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False, default=str)
        
        logger.info(f"   Saved output to: {filepath}")
        return filepath
        
    except Exception as e:
        logger.error(f"   Failed to save output: {e}")
        return None

def run_single_test(agent, test_num, prompt, expected_route, timestamp):
    """Run a single test case and return the result"""
    logger.info(f"\nTest {test_num}/3: {prompt}")
    
    try:
        # Run the agent
        result = agent.run_chat(
            user_message=prompt,
            image_path=IMAGE_PATH
        )
        
        # Extract results
        route = result.get('route', 'unknown')
        model = result.get('model', 'unknown')
        success = 'error' not in route.lower() and 'error' not in model.lower()
        
        logger.info(f"   Route: {route}")
        logger.info(f"   Model: {model}")
        logger.info(f"   Success: {success}")
        
        # Check if routing worked as expected
        routing_correct = route == expected_route
        logger.info(f"   Expected route: {expected_route}")
        logger.info(f"   Routing correct: {routing_correct}")
        
        # Save the model output
        saved_file = save_model_output(test_num, prompt, expected_route, result, timestamp)
        
        return {
            'test': test_num,
            'prompt': prompt,
            'expected_route': expected_route,
            'actual_route': route,
            'model': model,
            'success': success,
            'routing_correct': routing_correct,
            'saved_output_file': saved_file
        }
        
    except Exception as e:
        logger.error(f"   ERROR: {e}")
        error_result = {
            'test': test_num,
            'prompt': prompt,
            'expected_route': expected_route,
            'actual_route': 'error',
            'model': 'error',
            'success': False,
            'routing_correct': False,
            'error': str(e)
        }
        
        # Save the error output as well
        saved_file = save_model_output(test_num, prompt, expected_route, error_result, timestamp)
        error_result['saved_output_file'] = saved_file
        
        return error_result

def print_test_summary(results, saved_files, timestamp):
    """Print and save test summary"""
    logger.info("\n" + "="*50)
    logger.info("TEST SUMMARY")
    logger.info("="*50)
    
    total_tests = len(results)
    successful_tests = sum(1 for r in results if r['success'])
    correct_routing = sum(1 for r in results if r['routing_correct'])
    
    logger.info(f"Total tests: {total_tests}")
    logger.info(f"Successful executions: {successful_tests}/{total_tests}")
    logger.info(f"Correct routing: {correct_routing}/{total_tests}")
    logger.info(f"Saved outputs: {len(saved_files)} files")
    logger.info(f"Output directory: {OUTPUTS_DIR}")
    
    # Show individual results
    for result in results:
        status = "SUCCESS" if result['success'] else "ERROR"
        routing_status = "SUCCESS" if result['routing_correct'] else "ERROR"
        logger.info(f"{status} Test {result['test']}: {result['prompt'][:50]}...")
        logger.info(f"   Route: {result['actual_route']} {routing_status}")
        logger.info(f"   Model: {result['model']}")
        if 'saved_output_file' in result and result['saved_output_file']:
            logger.info(f"   Output saved: {os.path.basename(result['saved_output_file'])}")
    
    # Save a summary file
    summary_file = os.path.join(OUTPUTS_DIR, f"test_summary_{timestamp}.json")
    try:
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump({
                "timestamp": timestamp,
                "total_tests": total_tests,
                "successful_tests": successful_tests,
                "correct_routing": correct_routing,
                "results": results,
                "saved_files": saved_files,
                "image_path": IMAGE_PATH
            }, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"Test summary saved to: {summary_file}")
    except Exception as e:
        logger.error(f"Failed to save test summary: {e}")
    
    # Overall success
    all_passed = successful_tests == total_tests and correct_routing == total_tests
    
    if all_passed:
        logger.info("\nAll tests passed! Routing and tools work correctly.")
    else:
        logger.info(f"\n{total_tests - successful_tests} execution failures, {total_tests - correct_routing} routing failures")
    
    return all_passed

def test_routing_and_tools():
    """Test that routing works and tools execute successfully"""
    
    logger.info("Starting simple routing and tool execution test")
    
    # Create timestamp for this test run
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    logger.info(f"Test run timestamp: {timestamp}")
    
    # Check if test image exists
    if not os.path.exists(IMAGE_PATH):
        logger.error(f"ERROR Test image not found: {IMAGE_PATH}")
        return False
    
    # Initialize agent
    try:
        logger.info("Initializing AURA agent...")
        agent = AURAAgent()
        logger.info("SUCCESS Agent initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize agent: {e}")
        return False
    
    # Test cases: [prompt, expected_route]
    test_cases = [
        ("Detect pathologies in this chest X-ray", "pathology_detection"),
        ("Segment regions at [0.1, 0.1, 0.5, 0.5]", "medsam_segmentation"),
        ("Generate anatomical masks for lung regions", "anatomical_segmentation"),
    ]
    
    results = []
    saved_files = []
    
    # Run each test case
    for i, (prompt, expected_route) in enumerate(test_cases, 1):
        result = run_single_test(agent, i, prompt, expected_route, timestamp)
        results.append(result)
        if result.get('saved_output_file'):
            saved_files.append(result['saved_output_file'])
    
    # Print summary and return results
    return print_test_summary(results, saved_files, timestamp)

def main():
    """Main test runner"""
    success = test_routing_and_tools()
    if success:
        print("\nSUCCESS: All routing and tool tests passed!")
    else:
        print("\nFAILURE: Some tests failed. Check logs above.")
        exit(1)

if __name__ == "__main__":
    main()
