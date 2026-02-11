import numpy as np
import os
import cv2

def create_synthetic_data(height=600, width=800, output_dir='.'):
    """
    Generates a synthetic image (gradients + shapes) to simulate the 'shredded' problem.
    Saves:
        - ground_truth.npy: The original correct image data.
        - synthetic_shredded.npy: The row-permuted version.
        - synthetic_reference.png: A visual of the true image.
        - synthetic_shredded.png: A visual of the scrambled image.
    """
    # 1. Create a canvas
    img = np.zeros((height, width, 3), dtype=np.uint8)

    # 2. Add a vertical gradient background (crucial for visual continuity testing)
    for y in range(height):
        r = int(255 * y / height)
        g = int(255 * (height - y) / height)
        b = 100
        img[y, :, :] = [r, g, b]

    # 3. Draw some simple shapes to create local features
    # Circle
    cv2.circle(img, (width//2, height//2), 100, (255, 255, 0), -1)
    # Rectangle
    cv2.rectangle(img, (width//4, height//4), (width//2, height//2), (0, 255, 255), -1)
    # Line
    cv2.line(img, (0, 0), (width, height), (255, 0, 0), 5)
    
    # 4. Save Ground Truth
    np.save(os.path.join(output_dir, 'ground_truth.npy'), img)
    cv2.imwrite(os.path.join(output_dir, 'synthetic_reference.png'), img)
    print("Saved ground_truth.npy and synthetic_reference.png")

    # 5. Shred the data (Row Permutation)
    indices = np.random.permutation(height)
    shredded_img = img[indices, :, :]
    
    # 6. Save Shredded Data
    np.save(os.path.join(output_dir, 'shredded_data.npy'), shredded_img) # Saving as the Expected Input Name for the solver to pick up easily
    cv2.imwrite(os.path.join(output_dir, 'synthetic_shredded.png'), shredded_img)
    print("Saved shredded_data.npy and synthetic_shredded.png")
    
    return indices

if __name__ == "__main__":
    # Ensure numpy and opencv-python are installed
    # pip install numpy opencv-python
    create_synthetic_data()
