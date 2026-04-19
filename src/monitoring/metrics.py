import torch 
from sklearn.metrics import accuracy_score, classification_report 
from src.data.loader import load_dataset 
from src.models.inference import load_model 

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def evaluate_model(data_dir="data/labeled"):
    dataset, dataloader = load_dataset(data_dir, shuffle=False, train=False)
    
    model = load_model()
    model.eval()
    
    all_preds = [] 
    all_labels = [] 
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE)
            
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            
    acc = accuracy_score(all_labels, all_preds)
    
    print(f"\nAccuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=dataset.classes))
    
    return acc 

