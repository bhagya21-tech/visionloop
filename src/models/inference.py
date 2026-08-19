import json
import os 
import torch 
import torch.nn.functional as F 
from torchvision import models, transforms 
from PIL import Image 

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASSES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

def load_model(model_path="model.pth"):
    model = models.resnet18(weights=None)
    
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    
    model = model.to(DEVICE)
    model.eval()
    
    return model 

def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    
def predict_image(model, image_path, transform):
    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        outputs = model(img)
        probs = F.softmax(outputs, dim=1)
        
    confidence, pred_class = torch.max(probs, dim=1)
    
    return pred_class.item(), confidence.item()

def run_inference(unlabeled_dir="data/unlabeled/raw/seg_pred", use_cache=True):
    
    cache_path = "inference_results.json"
    
    # Load from cache
    if use_cache and os.path.exists(cache_path):
        print("Loading cached results....")
        with open(cache_path, "r") as f:
            return json.load(f)
        
    model = load_model()
    transform = get_transform()
    
    results = [] 
    
    
    for img_name in os.listdir(unlabeled_dir)[:1000]:
        img_path = os.path.join(unlabeled_dir, img_name)
        
        
        if not img_name.endswith(('.jpg', '.png', '.jpeg')):
            continue
        
        pred, conf = predict_image(model, img_path, transform)
        
        results.append({
            "image": img_name,
            "pred_class": CLASSES[pred],
            "confidence": conf
        })
        
    # Save results
    with open(cache_path, "w") as f:
        json.dump(results, f)
        
    print("Inference cached!")
        
    return results 

if __name__ == "__main__":
    results = run_inference()
    
    for r in results[:10]:
        print(r)
        
        
    