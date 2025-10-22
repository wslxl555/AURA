import os
import pandas as pd
import json
import time
import shutil
from PIL import Image
import numpy as np

# Set threading environment variables before importing transformers/torch
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1" 
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from agents.aura_agent_v2 import AURAAgent

# GLOBAL CONFIG
base_image_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/valid/"))
out_file = "test_outputs/difference_map_out/test_difference_map.json"
csv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/valid.csv"))
test_images_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../images/"))

df = pd.read_csv(csv_path)
stream_config = {"configurable": {"thread_id": "dummy_thread_diffmap", "run_id": "dummy_run_diffmap"}}
print(f"DataFrame loaded from {csv_path}, rows: {len(df)}")

# Sample data
results_data = []
df_sample = df.head(2) 

# Initialize agent
try:
    agent = AURAAgent()
    print("Agent initialized successfully")
except Exception as e:
    print(f"Error initializing agent: {e}")
    agent = None

def get_image_path(csv_path):
    """Clean and construct image path from CSV path"""
    rel_path = csv_path
    for prefix in ['CheXpert-v1.0-small/valid/', 'CheXpert-v1.0-small/', 'valid/']:
        if rel_path.startswith(prefix):
            rel_path = rel_path[len(prefix):]
    return os.path.join(base_image_dir, rel_path)

def create_test_counterfactual(original_path, output_path, modification_type="brightness"):
    """Create a synthetic counterfactual image for testing difference map"""
    try:
        image = Image.open(original_path).convert('L')
        image_array = np.array(image, dtype=np.float32)
        
        if modification_type == "brightness":
            # Increase brightness in the center region
            height, width = image_array.shape
            center_y, center_x = height // 2, width // 2
            radius = min(height, width) // 4
            
            y, x = np.ogrid[:height, :width]
            mask = (x - center_x)**2 + (y - center_y)**2 <= radius**2
            image_array[mask] = np.clip(image_array[mask] * 1.3, 0, 255)
            
        elif modification_type == "noise":
            # Add random noise to simulate pathology changes
            rng = np.random.default_rng(42)  # Fixed seed for reproducibility
            noise = rng.normal(0, 10, image_array.shape)
            image_array = np.clip(image_array + noise, 0, 255)
            
        elif modification_type == "geometric":
            # Create a small geometric change (simulating added pathology)
            height, width = image_array.shape
            center_y, center_x = height // 3, width // 3
            
            # Create a small circular "lesion"
            y, x = np.ogrid[:height, :width]
            radius = 20
            mask = (x - center_x)**2 + (y - center_y)**2 <= radius**2
            image_array[mask] = np.maximum(image_array[mask], 200)  # Bright spot
            
        elif modification_type == "edge_enhancement":
            # Enhance edges to simulate structural changes (simple edge detection without scipy)
            # Create a simple edge enhancement using gradient approximation
            gy, gx = np.gradient(image_array)
            edges = np.sqrt(gx**2 + gy**2)
            image_array = np.clip(image_array + edges * 0.3, 0, 255)
        
        # Save the modified image
        modified_image = Image.fromarray(image_array.astype(np.uint8))
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        modified_image.save(output_path)
        
        return True, f"Created {modification_type} counterfactual"
        
    except Exception as e:
        return False, f"Error creating counterfactual: {str(e)}"

# Test cases for difference map functionality
difference_map_test_cases = [
    {
        "prompt": "Generate a difference map between these two chest X-ray images",
        "modification_type": "brightness",
        "description": "Brightness modification test"
    },
    # {
    #     "prompt": "Create a difference map to show changes between the original and modified X-ray",
    #     "modification_type": "geometric", 
    #     "description": "Geometric change test"
    # },
    # {
    #     "prompt": "Show me the differences between these chest X-ray images",
    #     "modification_type": "noise",
    #     "description": "Noise addition test"
    # },
    # {
    #     "prompt": "Generate a colored difference map highlighting changes in these X-rays",
    #     "modification_type": "edge_enhancement",
    #     "description": "Edge enhancement test"
    # }
]

# Process each test case
for i in range(len(df_sample)):
    if agent is None:
        break
        
    row = df_sample.iloc[i]
    original_path = get_image_path(row['Path'])
    
    if not os.path.exists(original_path):
        print(f"Original image not found: {original_path}")
        continue

    print(f"\nProcessing case {i}: {original_path}")
    labels = {
        "cardiomegaly": row.get('Cardiomegaly', 0), 
        "pleural_effusion": row.get('Pleural Effusion', 0),
        "pneumonia": row.get('Pneumonia', 0)
    }
    
    # Test each modification type
    test_case = difference_map_test_cases[i % len(difference_map_test_cases)]
    modification_type = test_case["modification_type"]
    prompt = test_case["prompt"]
    description = test_case["description"]
    
    # Create counterfactual image for testing
    counterfactual_dir = os.path.join(os.path.dirname(__file__), "temp_counterfactuals")
    os.makedirs(counterfactual_dir, exist_ok=True)
    
    counterfactual_path = os.path.join(
        counterfactual_dir, 
        f"test_counterfactual_{i}_{modification_type}.png"
    )
    
    success, cf_message = create_test_counterfactual(
        original_path, 
        counterfactual_path, 
        modification_type
    )
    
    if not success:
        print(f"  Failed to create counterfactual: {cf_message}")
        continue
    
    print(f"  Created test counterfactual: {counterfactual_path}")
    print(f"  Test case: {description}")
    print(f"  Prompt: {prompt}")
    
    try:
        start_time = time.time()
        
        # Test difference map generation by directly calling the tool
        from tools.difference_map_tool_v2 import generate_difference_map
        
        result = generate_difference_map.invoke({
            "original_image_path": original_path,
            "counterfactual_image_path": counterfactual_path
        })
        
        processing_time = time.time() - start_time
        
        # Direct tool result processing
        route = "difference_map_direct"
        answer = result
        
        # Check for successful difference map generation
        success = 'error' not in result and 'difference_map_path' in result
        difference_map_path = result.get('difference_map_path')
        
        if success and difference_map_path:
            success = os.path.exists(difference_map_path)
        
        # Extract statistics
        stats = {
            'max_difference': result.get('max_difference'),
            'mean_difference': result.get('mean_difference'), 
            'change_percentage': result.get('change_percentage'),
            'significant_pixels': result.get('changed_pixels_significant'),
            'total_pixels': result.get('total_pixels')
        }
        
        results_data.append({
            "case_number": i,
            "original_path": original_path,
            "counterfactual_path": counterfactual_path,
            "modification_type": modification_type,
            "description": description,
            "prompt_text": prompt,
            "method": "direct_tool_call",
            "labels": labels,
            "route": route,
            "success": success,
            "difference_map_path": difference_map_path,
            "statistics": stats,
            "answer": str(answer)[:300] + "..." if len(str(answer)) > 300 else str(answer),
            "processing_time": round(processing_time, 2)
        })
        
        print(f"    Route: {route}")
        print(f"    Success: {success}")
        print(f"    Difference map: {difference_map_path}")
        print(f"    Time: {processing_time:.1f}s")
        
        if stats.get('change_percentage'):
            print(f"    Change percentage: {stats['change_percentage']:.2f}%")
        
    except Exception as e:
        print(f"    ERROR: {str(e)}")
        results_data.append({
            "case_number": i,
            "original_path": original_path,
            "counterfactual_path": counterfactual_path,
            "modification_type": modification_type,
            "description": description,
            "prompt_text": prompt,
            "method": "direct_tool_call",
            "labels": labels,
            "route": "error",
            "success": False,
            "difference_map_path": None,
            "statistics": {},
            "answer": f"ERROR: {str(e)}",
            "processing_time": 0
        })

# Test with existing sample images
print("\n=== Testing with sample images ===")
sample_images = []
for filename in os.listdir(test_images_dir):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        sample_images.append(os.path.join(test_images_dir, filename))

if len(sample_images) >= 1:
    # Create a simple test by duplicating and modifying an existing image
    original_sample = sample_images[0]
    temp_modified = os.path.join(os.path.dirname(__file__), "temp_counterfactuals", "modified_sample.png")
    
    success, msg = create_test_counterfactual(original_sample, temp_modified, "brightness")
    
    if success:
        try:
            start_time = time.time()
            prompt = "Create a difference map between these two X-ray images to highlight the changes"
            
            # Direct tool call for sample test
            from tools.difference_map_tool_v2 import generate_difference_map
            result = generate_difference_map.invoke({
                "original_image_path": original_sample,
                "counterfactual_image_path": temp_modified
            })
            processing_time = time.time() - start_time
            
            answer = result
            route = "difference_map_direct"
            
            success = 'error' not in result and 'difference_map_path' in result
            difference_map_path = result.get('difference_map_path')
            
            results_data.append({
                "case_number": "sample_test",
                "original_path": original_sample,
                "counterfactual_path": temp_modified,
                "modification_type": "brightness",
                "description": "Sample image brightness test",
                "prompt_text": prompt,
                "method": "direct_tool_call",
                "labels": {"test_case": True},
                "route": route,
                "success": success,
                "difference_map_path": difference_map_path,
                "statistics": {
                    'max_difference': result.get('max_difference'),
                    'mean_difference': result.get('mean_difference'),
                    'change_percentage': result.get('change_percentage')
                },
                "answer": str(answer)[:300] + "..." if len(str(answer)) > 300 else str(answer),
                "processing_time": round(processing_time, 2)
            })
            
            print(f"Sample test - Route: {route}, Success: {success}, Time: {processing_time:.1f}s")
            if success and result.get('change_percentage'):
                print(f"Sample test - Change detected: {result['change_percentage']:.2f}%")
            
        except Exception as e:
            print(f"Sample test ERROR: {str(e)}")

# Save results
output_path = os.path.join(os.path.dirname(__file__), out_file)
with open(output_path, "w") as f:
    json.dump(results_data, f, indent=2)

print("\n=== DIFFERENCE MAP TEST RESULTS ===")
print(f"Total test cases: {len(results_data)}")
print(f"Results saved to: {output_path}")

# Statistics
successful = [r for r in results_data if r['success']]
route_counts = {}
for r in results_data:
    route = r['route']
    route_counts[route] = route_counts.get(route, 0) + 1

print(f"Successful difference maps: {len(successful)}/{len(results_data)}")
print(f"Success rate: {(len(successful)/len(results_data)*100):.1f}%")

print("\nRouting distribution:")
for route, count in sorted(route_counts.items()):
    print(f"  {route}: {count}")

if successful:
    avg_time = sum(r['processing_time'] for r in successful) / len(successful)
    print(f"Average processing time: {avg_time:.1f}s")

# Analyze difference map statistics
stats_available = [r for r in results_data if r['statistics'] and r['statistics'].get('change_percentage')]
if stats_available:
    avg_change = sum(r['statistics']['change_percentage'] for r in stats_available) / len(stats_available)
    print(f"Average change percentage: {avg_change:.2f}%")

# Sample successful result
if successful:
    sample = successful[0]
    print("\nSample successful result:")
    print(f"  Modification type: {sample['modification_type']}")
    print(f"  Route: {sample['route']}")
    print(f"  Difference map: {sample['difference_map_path']}")
    print(f"  Time: {sample['processing_time']}s")
    
    if sample['statistics'].get('change_percentage'):
        print(f"  Change detected: {sample['statistics']['change_percentage']:.2f}%")

# Cleanup temporary files
temp_dir = os.path.join(os.path.dirname(__file__), "temp_counterfactuals")
if os.path.exists(temp_dir):
    try:
        shutil.rmtree(temp_dir)
        print(f"\nCleaned up temporary files in {temp_dir}")
    except Exception as e:
        print(f"\nWarning: Could not clean up temporary files: {e}")

print("\n=== Test completed ===")
