import os 
import shutil 

from src.models.inference import run_inference 

def compute_uncertainty(results):
    """
    Adds uncertainty score to each prediction
    """
    for r in results:
        r["uncertainty"] = 1 - r["confidence"]
    return results 

def select_top_uncertain(results, k=50):
    """  
    Select top-k most uncertain samples 
    """
    sorted_results = sorted(results, key=lambda x: x["uncertainty"], reverse=True)
    return sorted_results[:k]

def move_to_annotation_queue(selected, source_dir="data/unlabeled/raw/seg_pred/seg_pred", target_dir="data/annotation_queue"):
    """   
    Move selected images to annotation queue
    """
    os.makedirs(target_dir, exist_ok=True)
    
    for item in selected:
        src_path = os.path.join(source_dir, item["image"])
        dest_path = os.path.join(target_dir, item["image"])
        
        if os.path.exists(src_path):
            shutil.move(src_path, dest_path)
            
def run_active_learning_step(k=50):
    """
    Full pipeline:
    1. Run inference
    2. Compute uncertainty
    3. Select top uncertain samples 
    4. Move them to annotation queue
    """    
    
    print("Running inference...")
    results = run_inference() 
    
    print("Computing uncertainty...")
    results = compute_uncertainty(results)
    
    print("Selecting most uncertain samples...")
    selected = select_top_uncertain(results, k=k)
    
    print(f"Selected {len(selected)} samples")
    
    print("Moving to annotation queue...")
    move_to_annotation_queue(selected) 
    
    print("Done. Samples ready for annotation.")
    
    return selected 

if __name__ == "__main__":
    selected_samples = run_active_learning_step(k=50)
    
    print("\nTop uncertain samples:")
    for s in selected_samples[:10]:
        print(s)
    