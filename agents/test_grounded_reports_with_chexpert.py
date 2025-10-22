import os
import pandas as pd
import json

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
out_file = "test_outputs/grounded_report_out/test_grounded_reports.json"
csv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/valid.csv"))
print("Looking for CSV at:", csv_path)
print("File exists?", os.path.exists(csv_path))
print("Base image directory:", base_image_dir)
print("Base image dir exists?", os.path.exists(base_image_dir))

df = pd.read_csv(csv_path)
stream_config = {"configurable": {"thread_id": "dummy_thread_grounded", "run_id": "dummy_run_grounded"}}
print("DataFrame loaded, number of rows:", len(df))

# Optional sampling for quick testing 
results_data = []
df_1 = df[df['Cardiomegaly'] == 1].head(1)
df_0 = df[df['Cardiomegaly'] == 0].head(1)
filtered_df = pd.concat([df_0, df_1]).reset_index(drop=True)

# Initialize agent with error handling
try:
    print("Initializing AURA agent...")
    agent = AURAAgent()
    print("Agent initialized successfully")
except Exception as e:
    print(f"Error initializing agent: {e}")
    print("This may be due to model loading issues. Continuing with limited functionality...")
    agent = None

for i in range(len(filtered_df)):
    if agent is None:
        print("Agent not available, skipping processing...")
        break
        
    rel_image_path = filtered_df.iloc[i]['Path']
    
    # Remove 'CheXpert-v1.0-small/valid/' if present and construct correct path
    if rel_image_path.startswith('CheXpert-v1.0-small/valid/'):
        rel_image_path = rel_image_path[len('CheXpert-v1.0-small/valid/'):]
    elif rel_image_path.startswith('CheXpert-v1.0-small/'):
        rel_image_path = rel_image_path[len('CheXpert-v1.0-small/'):]
        # Remove 'valid/' if it's still there
        if rel_image_path.startswith('valid/'):
            rel_image_path = rel_image_path[len('valid/'):]
    
    image_path = os.path.join(base_image_dir, rel_image_path)
    print(f"Looking for image at: {image_path}")
    
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        print(f"Original path from CSV: {filtered_df.iloc[i]['Path']}")
        print(f"Processed rel_image_path: {rel_image_path}")
        print("Base directory contents:")
        if os.path.exists(base_image_dir):
            for item in os.listdir(base_image_dir)[:5]:  # Show first 5 items
                print(f"  {item}")
        continue

    label = 'cardiomegaly' if filtered_df.iloc[i]['Cardiomegaly'] == 1 else 'normal'

    # Test grounded report generation with different prompts
    grounded_prompts = [
        # "Generate a grounded radiology report for this chest X-ray with visual annotations for each finding.",
        # "Create a detailed radiology report with bounding boxes showing the location of abnormalities.",
        # "Provide a grounded report that highlights anatomical structures and pathological findings with visual markers.",
        "Generate a grounded report focusing on cardiomegaly and cardiac findings with visual annotations."
    ]
    
    for prompt_idx, prompt in enumerate(grounded_prompts):
        print(f"\nProcessing case {i}, prompt {prompt_idx + 1}: {prompt[:50]}...")
        
        try:
            print(f"Running chat with agent for case {i}, prompt {prompt_idx + 1}...")
            result = agent.run_chat(user_message=prompt, image_path=image_path)
            answer = result.get('answer')
            route_ = result.get('route')
            model = result.get('model')
            
            # Check if the result contains grounding information
            grounding_info = None
            if isinstance(answer, dict):
                # If answer is a dict, it might contain grounding information
                grounding_info = {
                    "report": answer.get('report', str(answer)),
                    "groundings": answer.get('groundings', []),
                    "has_groundings": bool(answer.get('groundings'))
                }
                display_answer = answer.get('report', str(answer))
            elif isinstance(answer, str):
                # If answer is a string, check if it mentions grounding
                grounding_info = {
                    "report": answer,
                    "groundings": [],
                    "has_groundings": "grounding" in answer.lower() or "bounding" in answer.lower()
                }
                display_answer = answer
            else:
                grounding_info = {
                    "report": str(answer),
                    "groundings": [],
                    "has_groundings": False
                }
                display_answer = str(answer)
            
            results_data.append({
                "thread_id": stream_config["configurable"]["thread_id"],
                "run_id": stream_config["configurable"]["run_id"],
                "case_number": i,
                "prompt_number": prompt_idx + 1,
                "prompt_text": prompt,
                "image_path": image_path,
                "ground_truth_label": label,
                "llm_output": display_answer,
                "route": route_,
                "model": model,
                "grounding_info": grounding_info
            })
            
            print(f"Response route: {route_}")
            print(f"Model used: {model}")
            print(f"Has grounding info: {grounding_info['has_groundings']}")
            print(f"Number of groundings: {len(grounding_info['groundings'])}")
            print(f"Report preview: {display_answer[:200]}...")
            
        except Exception as e:
            print(f"Error processing case {i}, prompt {prompt_idx + 1}: {str(e)}")
            results_data.append({
                "thread_id": stream_config["configurable"]["thread_id"],
                "run_id": stream_config["configurable"]["run_id"],
                "case_number": i,
                "prompt_number": prompt_idx + 1,
                "prompt_text": prompt,
                "image_path": image_path,
                "ground_truth_label": label,
                "llm_output": f"ERROR: {str(e)}",
                "route": "error",
                "model": "error",
                "grounding_info": {
                    "report": f"Error occurred: {str(e)}",
                    "groundings": [],
                    "has_groundings": False
                }
            })
    
    # Verify image exists for assertion
    assert os.path.exists(image_path), f"Image should exist at {image_path}"

# Write results to file
output_path = os.path.abspath(os.path.join(os.path.dirname(__file__), out_file))
with open(output_path, "w") as f:
    json.dump(results_data, f, indent=2)

print(f"\nResults written to {output_path}")
print(f"Total test cases processed: {len(results_data)}")

# Summary statistics
successful_cases = [r for r in results_data if r['route'] != 'error']
grounded_cases = [r for r in results_data if r['grounding_info']['has_groundings']]

print(f"Successful cases: {len(successful_cases)}")
print(f"Cases with grounding info: {len(grounded_cases)}")

if grounded_cases:
    print("\nSample grounded report:")
    sample = grounded_cases[0]
    print(f"Image: {sample['image_path']}")
    print(f"Prompt: {sample['prompt_text']}")
    print(f"Route: {sample['route']}")
    print(f"Number of groundings: {len(sample['grounding_info']['groundings'])}")
    print(f"Report: {sample['grounding_info']['report'][:300]}...")
