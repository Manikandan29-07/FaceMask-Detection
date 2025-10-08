import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os


IMG_WIDTH = 224
IMG_HEIGHT = 224
BATCH_SIZE = 32

base_dir = 'data'
train_dir = os.path.join(base_dir,'train')
test_dir = os.path.join(base_dir,'test')

# Data Augmentation
# ImageDataGenerator 
train_data_generator = ImageDataGenerator(
    rescale = 1./255,   # Normalize pixel values from 0-255 to 0-1
    rotation_range = 40,
    width_shift_range = 0.2,
    height_shift_range = 0.2,    #Randomly shift image width/height by 20%.
    zoom_range= 0.2,
    shear_range = 0.2,
    horizontal_flip = True,
    fill_mode = 'nearest'  # Fills in new pixels created after transformation.
)

# ImageDataGenerator for Validation data (Only data Normalization)

test_data_generator = ImageDataGenerator(
    rescale = 1./255
)

#Load Images from training directory and create generators
train_generator = train_data_generator.flow_from_directory(
    train_dir,
    target_size = (IMG_WIDTH,IMG_HEIGHT),
    batch_size = BATCH_SIZE,
    class_mode = 'categorical',
    shuffle = True
)

test_generator = test_data_generator.flow_from_directory(
    test_dir,
    target_size = (IMG_WIDTH,IMG_HEIGHT),
    batch_size = BATCH_SIZE,
    class_mode = 'categorical',
    shuffle = False
)

print(f"Found {train_generator.samples} training images belonging to {train_generator.num_classes} classes.")
print(f"Found {test_generator.samples} validation images belonging to {test_generator.num_classes} classes.")
print("Data Generators have been set up and are ready to use")