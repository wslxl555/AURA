import os
import pandas as pd
import json
from agents.aura_agent_v2 import AURAAgent

# GLOBAL CONFIG
base_image_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/valid/"))
out_file = "test_outputs/report_out/test_report_generation.json"
csv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/valid.csv"))
print("Looking for CSV at:", csv_path)
print("File exists?", os.path.exists(csv_path))
print("Base image directory:", base_image_dir)
print("Base image dir exists?", os.path.exists(base_image_dir))

df = pd.read_csv(csv_path)
stream_config = {"configurable": {"thread_id": "dummy_thread", "run_id": "dummy_run"}}
print("DataFrame loaded, number of rows:", len(df))

# optional sampling for quick testing
results_data = []
df_0 = df[df['Cardiomegaly'] == 0].head(1)
df_1 = df[df["Cardiomegaly"] == 1].head(1)
filtered_df = pd.concat([df_0, df_1]).reset_index(drop=True)

# Initialize agent
agent = AURAAgent()
for i in range(len(filtered_df)):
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
    prompt = "Generate a detailed radiology report on cardiomegaly for this chest X-ray."
    result = agent.run_chat(user_message=prompt, image_path=image_path)
    answer = result.get('answer')
    route_ = result.get('route')
    model = result.get('model')
    results_data.append({
        "thread_id": stream_config["configurable"]["thread_id"],
        "run_id": stream_config["configurable"]["run_id"],
        "case_number": i,
        "image_path": image_path,
        "ground_truth_label": label,
        "llm_output": answer,
        "route": route_,
        "model": model
    })
    print(results_data[-1])
    assert os.path.exists(image_path)
    
# Write results to file
output_path = os.path.abspath(os.path.join(os.path.dirname(__file__),out_file))
with open(output_path, "w") as f:
    json.dump(results_data, f, indent=2)
print(f"Results written to {output_path}")
