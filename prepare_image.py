import sys
import os
import numpy as np

def install_pillow():
    print("PIL and cv2 not found. Attempting to install Pillow...")
    import subprocess
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pillow"])
        print("Pillow installed successfully.")
        global Image
        from PIL import Image
        return True
    except Exception as e:
        print(f"Failed to install Pillow: {e}")
        return False

try:
    from PIL import Image
    print("Using PIL for image loading.")
except ImportError:
    try:
        import cv2
        print("Using OpenCV for image loading.")
        Image = None
    except ImportError:
        print("Neither PIL nor OpenCV found.")
        # Attempt to install if user allows, or just fail? 
        # Since this is a script, auto-install might be aggressive, but helpful.
        # Let's try to install or exit.
        if not install_pillow():
            print("Please run: pip install pillow")
            sys.exit(1)

def convert_to_npy(input_path):
    if not os.path.exists(input_path):
        print(f"Error: File {input_path} not found.")
        sys.exit(1)

    print(f"Converting {input_path}...")
    
    if 'PIL' in sys.modules:
        img = Image.open(input_path).convert('RGB')
        data = np.array(img)
    elif 'cv2' in sys.modules:
        data = cv2.imread(input_path)
        if data is None:
            print("Error: Failed to load image with OpenCV.")
            sys.exit(1)
        data = cv2.cvtColor(data, cv2.COLOR_BGR2RGB)
    
    output_path = os.path.splitext(input_path)[0] + ".npy"
    np.save(output_path, data)
    print(f"Saved {output_path} with shape {data.shape}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        # Default fallback
        target = "shredded_level_2.png"
    else:
        target = sys.argv[1]
    
    convert_to_npy(target)
