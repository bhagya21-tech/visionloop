import torch 
import torch.nn as nn
import torch.optim as optim
from torchvision.models import resnet18, ResNet18_Weights 
 
from src.data.loader import load_dataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu" 

def train_model(data_dir, epochs=5, batch_size=32):
    
    dataset, dataloader = load_dataset(
        data_dir,
        batch_size=batch_size,
        shuffle=True,
        train=True
    )
    
    if len(dataset) == 0:
        raise ValueError("Dataset is empty. Check your labeled folder.")
    
    num_classes = len(dataset.classes)
    
    print("Classes:", dataset.classes)
    print("Total samples:", len(dataset))
    
    # Load pretrained model 
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    
    
    # Replace final layer 
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    
    model = model.to(DEVICE)
    
    # Loss + Optimizer 
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop 
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for images, labels in dataloader: 
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{epoch}] Loss: {total_loss:.4f}")
        
    # Save model 
    torch.save(model.state_dict(), "model.pth")
    print("Model saved as model.pth")
    
    return model 

if __name__ == "__main__":
    train_model("data/labeled")
            
        
    