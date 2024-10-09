import pickle
import numpy as np
import os
import csv
from PIL import Image

def unpickle(file):
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict

# Path to the extracted CIFAR-10 batches
data_path = '/home/ida01/ew2218/delta/CIFAR10/raw/cifar-10-batches-py'
save_image_dir = '/home/ida01/ew2218/delta/CIFAR10/train'  # Directory to save images
os.makedirs(save_image_dir, exist_ok=True)

# Step 2: Load all data batches and concatenate them
data = []
labels = []

# CIFAR-10 has 5 data batches, named 'data_batch_1' to 'data_batch_5'
for i in range(1, 6):
    batch_name = os.path.join(data_path, f'data_batch_{i}')
    batch_data = unpickle(batch_name)
    
    # Append the data and labels from each batch
    data.append(batch_data[b'data'])
    labels.append(batch_data[b'labels'])

# Convert to numpy arrays for easier handling
data = np.concatenate(data)
labels = np.concatenate(labels)

# CIFAR-10 image dimensions
img_size = 32
num_channels = 3  # RGB

# Step 3: Save each image and write the corresponding label to a CSV file
csv_file = '/home/ida01/ew2218/delta/CIFAR10/train_labels.csv'

with open(csv_file, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['filename', 'label'])  # Write CSV header
    
    for idx, (image_data, label) in enumerate(zip(data, labels)):
        # Reshape the image data (flattened 32x32x3) into a 32x32x3 array
        img = image_data.reshape((num_channels, img_size, img_size)).transpose(1, 2, 0)  # Convert to HWC format
        
        # Convert the image data to an actual image (PIL format)
        img_pil = Image.fromarray(img)
        
        # Define the image filename and save the image
        img_filename = f'image_{idx + 1}.png'
        img_pil.save(os.path.join(save_image_dir, img_filename))
        
        # Write the filename and label to the CSV file
        writer.writerow([img_filename, label])

print(f"Images saved to: {save_image_dir}")
print(f"Labels CSV saved to: {csv_file}")