import os
import pandas as pd
import json
import time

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
out_file = "test_outputs/counterfactual_out/test_counterfactual.json"
csv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/valid.csv"))

df = pd.read_csv(csv_path)
stream_config = {"configurable": {"thread_id": "dummy_thread_counterfactual", "run_id": "dummy_run_counterfactual"}}
print(f"DataFrame loaded from {csv_path}, rows: {len(df)}")

# Sample data: 2 cases with cardiomegaly, 2 normal cases
results_data = []
df_1 = df[df['Cardiomegaly'] == 1].head(1)
df_0 = df[df['Cardiomegaly'] == 0].head(1)
filtered_df = pd.concat([df_0, df_1]).reset_index(drop=True)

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

# Test prompts for counterfactual editing
counterfactual_prompts = [
    {"prompt": "Remove cardiomegaly from this chest X-ray", "tool": "radedit", "target": "cardiomegaly"},
    {"prompt": "Add pleural effusion to this chest X-ray", "tool": "radedit", "target": "pleural_effusion"},
    {"prompt": "Remove cardiomegaly", "tool": "prism", "target": "cardiomegaly"},
]

for i in range(len(filtered_df)):
    if agent is None:
        break
        
    row = filtered_df.iloc[i]
    image_path = get_image_path(row['Path'])
    
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        continue

    print(f"\nProcessing case {i}: {image_path}")
    labels = {"cardiomegaly": row['Cardiomegaly'], "pleural_effusion": row['Pleural Effusion']}
    
    for prompt_idx, prompt_config in enumerate(counterfactual_prompts):
        prompt = prompt_config["prompt"]
        tool_type = prompt_config["tool"]
        target = prompt_config["target"]
        
        print(f"  Prompt {prompt_idx + 1} ({tool_type}): {prompt}")
        
        # Skip if trying to remove pathology that's not present
        if "remove" in prompt.lower() and target in labels and labels[target] != 1:
            print(f"  Skipping - no {target} to remove")
            continue
        
        try:
            start_time = time.time()
            result = agent.run_chat(user_message=prompt, image_path=image_path)
            processing_time = time.time() - start_time
            
            answer = result.get('answer', {})
            route = result.get('route')
            
            # Extract editing info
            success = isinstance(answer, dict) and (answer.get('counterfactual_image_path') or answer.get('output_path'))
            
            results_data.append({
                "case_number": i,
                "prompt_text": prompt,
                "tool_type": tool_type,
                "target": target,
                "image_path": image_path,
                "labels": labels,
                "route": route,
                "success": success,
                "answer": str(answer)[:200] + "..." if len(str(answer)) > 200 else str(answer),
                "processing_time": round(processing_time, 2)
            })
            
            print(f"    Route: {route}, Success: {success}, Time: {processing_time:.1f}s")
            
        except Exception as e:
            print(f"    ERROR: {str(e)}")
            results_data.append({
                "case_number": i,
                "prompt_text": prompt,
                "tool_type": tool_type,
                "target": target,
                "image_path": image_path,
                "labels": labels,
                "route": "error",
                "success": False,
                "answer": f"ERROR: {str(e)}",
                "processing_time": 0
            })

# Save results
output_path = os.path.join(os.path.dirname(__file__), out_file)
with open(output_path, "w") as f:
    json.dump(results_data, f, indent=2)

print("\n=== RESULTS ===")
print(f"Total cases: {len(results_data)}")
print(f"Results saved to: {output_path}")

# Statistics
successful = [r for r in results_data if r['success']]
radedit_success = [r for r in results_data if r['tool_type'] == 'radedit' and r['success']]
prism_success = [r for r in results_data if r['tool_type'] == 'prism' and r['success']]

print(f"Successful edits: {len(successful)}/{len(results_data)}")
print(f"RadEdit successes: {len(radedit_success)}")
print(f"PRISM successes: {len(prism_success)}")

if successful:
    avg_time = sum(r['processing_time'] for r in successful) / len(successful)
    print(f"Average processing time: {avg_time:.1f}s")

# Sample successful result
if successful:
    sample = successful[0]
    print("\nSample result:")
    print(f"  Tool: {sample['tool_type']}")
    print(f"  Target: {sample['target']}")
    print(f"  Route: {sample['route']}")
    print(f"  Time: {sample['processing_time']}s")
