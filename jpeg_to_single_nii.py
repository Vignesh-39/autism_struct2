import numpy as np
import nibabel as nib
from PIL import Image

# Input JPEG file (your path)
input_file = r"D:\autism_struct2\Autism\autistic\images.jpeg"

# Output NIfTI file (same folder, with .nii extension)
output_file = r"D:\autism_struct2\Autism\autistic\images.nii"

# Load the JPEG image
img = Image.open(input_file).convert("L")  # grayscale
img_array = np.array(img)

# Expand dimensions to make it 3D (H, W, 1 slice)
volume = np.expand_dims(img_array, axis=-1)

# Create NIfTI image
nii_img = nib.Nifti1Image(volume, affine=np.eye(4))

# Save the NIfTI file
nib.save(nii_img, output_file)

print(f"✅ Converted {input_file} → {output_file}")
