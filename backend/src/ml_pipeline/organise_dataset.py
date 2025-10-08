import os
import shutil
import random

base_dir = 'data'
train = os.path.join(base_dir,'train')
test = os.path.join(base_dir, 'test')
train_correct = os.path.join(train, 'correct')
train_incorrect = os.path.join(train, 'incorrect')
train_unmasked = os.path.join(train,'unmasked')
test_correct = os.path.join(test,'correct')
test_incorrect = os.path.join(test,'incorrect')
test_unmasked = os.path.join(test,'unmasked')

for directory in [train_correct, train_incorrect, train_unmasked, test_correct, test_incorrect, test_unmasked] :
    os.makedirs(directory, exist_ok=True)
    
#Split data and move

original_correct_masked = 'dataset/Correct'
original_incorrect_masked = 'dataset/Incorrect'
original_unmasked = 'dataset/NoMask'

# Listing the whole images

correct_images = os.listdir(original_correct_masked)
incorrect_images = os.listdir(original_incorrect_masked)
unmasked_images = os.listdir(original_unmasked)

# Shuffle the images
random.shuffle(correct_images)
random.shuffle(incorrect_images)
random.shuffle(unmasked_images)

# set the split point => 80% for training
split_point_correct = int(len(correct_images)*0.8)
split_point_incorrect = int(len(incorrect_images)*0.8)
split_point_unmasked = int(len(unmasked_images)*0.8)

for i, filename in enumerate(correct_images):
    if i < split_point_correct :
        shutil.move(os.path.join(original_correct_masked, filename), os.path.join(train_correct,filename))
    else:
        shutil.move(os.path.join(original_correct_masked, filename), os.path.join(test_correct, filename))
print()           
print("Correctly masked images splited")       
        
for i, filename in enumerate(incorrect_images):
    if i < split_point_incorrect :
        shutil.move(os.path.join(original_incorrect_masked, filename), os.path.join(train_incorrect, filename))
    else :
        shutil.move(os.path.join(original_incorrect_masked, filename), os.path.join(test_incorrect, filename))
print()           
print("Incorrectly masked images splited")       
        
for i, filename in enumerate(unmasked_images):
    if i < split_point_unmasked :
        shutil.move(os.path.join(original_unmasked, filename), os.path.join(train_unmasked), filename)
    else :
        shutil.move(os.path.join(original_unmasked, filename), os.path.join(test_unmasked), filename)
         
print()           
print("Unmasked images splited")