import shutil 
from pathlib import Path 

from sklearn.model_selection import train_test_split 

# ==============================
# CONFIGURATION 
# ==============================
SOURCE_DIR = Path("data/labeled")
SPLIT_DIR = Path("data/splits")

RANDOM_STATE = 42

TRAIN_RATIO = 0.70 
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",

}

# ======================================
# Collect images 
# ======================================

def collect_images():
    """
    Collect all images from data/labeled/<class>/.

    Returns:
        image_paths: list of image file paths
        labels: corresponding class labels

    """ 

    image_paths = []
    labels = []

    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Source dataset not found: {SOURCE_DIR}"
        )

    for class_dir in sorted(SOURCE_DIR.iterdir()):
        if not class_dir.is_dir():
            continue

        class_name = class_dir.name 

        for image_path in class_dir.iterdir():

            if image_path.is_file() and (
                image_path.suffix.lower() in IMAGE_EXTENSIONS
            ):

                image_paths.append(image_path)
                labels.append(class_name)

    return image_paths, labels

# ===============================================
# Create directories
# ===============================================

def create_split_directories(classes):
    """
    Create:

    data/splits/
        train/
        validation/
        test/

    with a folder for every class.
    """ 

    for split_name in ["train", "validation", "test"]:

        for class_name in classes:

            directory = (
                SPLIT_DIR
                / split_name
                / class_name
            )

            directory.mkdir(
                parents=True,
                exist_ok=True
            )

# ===========================================
# COPY IMAGES
# ============================================

def copy_images(
        images_paths,
        labels,
        split_name
):

    """
    Copy images into their corresponding split/class folder.
    """ 

    copied = 0 

    for image_path, label in zip(
        images_paths,
        labels
    ):

        destination = (
            SPLIT_DIR 
            / split_name
            / label
            / image_path.name
        )

        shutil.copy2(
            image_path,
            destination
        )

        copied += 1


    return copied

# ======================================
# Main splitting logic
# ======================================

def split_dataset():

    print("=" * 50)
    print("VisionLoop Dataset Splitter")
    print("=" * 50)

    # =========================================
    # Collect dataset
    # =========================================

    image_paths, labels = collect_images()

    if not image_paths:

        raise ValueError(
            "No valid images found in data/labeled"
        )

    print(f"\nTotal images: {len(image_paths)}")

    classes = sorted(set(labels))

    print("\nClasses:")

    for class_name in classes:

        count = labels.count(class_name)

        print(
            f" {class_name}: {count}"
        )

    # =======================================
    # Check split ratios
    # =======================================

    total_ratio = (
        TRAIN_RATIO
        + VALIDATION_RATIO
        + TEST_RATIO
    )

    if abs(total_ratio - 1.0) > 1e-6:

        raise ValueError(
            "TRAIN_RATIO + VALIDATION_RATIO + "
            "TEST_RATIO must equal 1.0"
        )

    # =============================================
    # First Split
    # 
    # 70% training
    # 30% training
    # ==============================================

    train_paths, temp_paths, train_labels, temp_labels = (
        train_test_split(
            image_paths,
            labels,
            test_size=(
                VALIDATION_RATIO
                + TEST_RATIO
            ),
            random_state=RANDOM_STATE,
            stratify=labels,

        )
    )

    # ==================================
    # Second Split :
    # 
    # 15% validation
    # 15% test
    # 
    # temp = 30%
    # half of temp = 15%
    # ==================================

    validation_paths, test_paths, validation_labels, test_labels = (
        train_test_split(
            temp_paths,
            temp_labels,
            test_size=0.5,
            random_state=RANDOM_STATE,
            stratify=temp_labels,
        )
    )

    # =================================
    # Create directories
    # ================================= 

    create_split_directories(classes)

    # COPY images

    train_count = copy_images(
        train_paths,
        train_labels,
        "train"
    )

    validation_count = copy_images(
        validation_paths,
        validation_labels,
        "validation"
    )

    test_count = copy_images(
        test_paths,
        test_labels,
        "test"
    )

    # Summary 

    print("\n" + "=" * 50)
    print("Dataset Split Complete")
    print("=" * 50)

    print(f"Training:  {train_count}")
    print(f"Validation: {validation_count}")
    print(f"Test:   {test_count}")

    print(f"\nRandom seed: {RANDOM_STATE}")

    print(f"Output: {SPLIT_DIR}")

# Entry point

if __name__ == "__main__":
    split_dataset()