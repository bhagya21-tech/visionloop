import os 
import shutil

def move_to_labeled(source_dir="data/annotation_queue", target_dir="data/labeled"):
    """ 
    Moves labeled images from annotation_queue to labeled folders 
    """
    
    moved = 0 
    
    for cls in os.listdir(target_dir):
        class_path = os.path.join(target_dir, cls) 
        
        if not os.path.isdir(class_path):
            continue
        
        for img_name in os.listdir(source_dir):
            src_path = os.path.join(source_dir, img_name)
            
            if not os.path.exists(src_path):
                continue
            # Note: assumes user already labeled via folder move 
            dest_path = os.path.join(class_path, img_name)
            
            if os.path.exists(dest_path):
                shutil.move(src_path, dest_path)
                moved += 1
                
        
    print(f"Moved {moved} images to labeled dataset") 
           