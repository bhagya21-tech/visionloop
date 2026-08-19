import os
import cv2 
import shutil 

RAW_DIR = "data/annotation_queue" 
LABELED_DIR = "data/labeled" 

classes = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

# Create class folders
for cls in classes:
    os.makedirs(os.path.join(LABELED_DIR, cls), exist_ok=True)
    
# Get all images paths
images = []

for root, dirs, files in os.walk(RAW_DIR):
    for file in files:
        if file.endswith(('.jpg', '.png', '.jpeg')):
            images.append(os.path.join(root, file))
            
print("Press Keys:")
for i, cls in enumerate(classes):
    print(f"{i} → {cls}")
    
print("q → quit")


# Loop through images

for img_path in images:
    
    img_name = os.path.basename(img_path)
    
    # Step1: Read image
    img = cv2.imread(img_path)
    
    # Step2: Check if valid
    if img is None:
        print(f"Skipping invaid file: {img_path}")
        continue
    # Step3: Resize 
    
    img = cv2.resize(img, (400, 400))
    
    # Show image 
    cv2.imshow("Image", img)
    
    key = cv2.waitKey(0) & 0xFF # Fix : normalize key 
    
    
    if key == ord('q'):
        break 
    
    elif key in [ord(str(i)) for i in range(len(classes))]:
        idx = int(chr(key))
        
        dest = os.path.join(LABELED_DIR, classes[idx], img_name)
        shutil.move(img_path, dest)
        
        print(f"Moved → {classes[idx]}")
                        
cv2.destroyAllWindows()
        
