from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from data_preprocessor import test_generator, train_generator


IMG_WIDTH = 224
IMG_HEIGHT = 224
BATCH_SIZE = 32

vgg_base_model = VGG16(
    weights = 'imagenet',
    include_top = False,
    input_shape = (IMG_WIDTH, IMG_HEIGHT, 3)
)

# Freeze the layers of the base model
vgg_base_model.trainable = False


#Build the new classifier on top of the base_model
flattenLayer = Flatten()(vgg_base_model.output)

dense1 = Dense(512, activation = 'relu')(flattenLayer)
output_layer = Dense(3,activation = 'softmax')(dense1)

# Final Model 
model = Model(inputs = vgg_base_model.input, outputs = output_layer)

#compile the model 
model.compile(
    optimizer = Adam(learning_rate = 0.0001),
    loss = 'categorical_crossentropy',
    metrics = ['accuracy']
)

# model.summary()

EPOCHS = 10

training = model.fit(
    train_generator,
    steps_per_epoch = train_generator.samples // BATCH_SIZE,
    epochs = EPOCHS,
    validation_data = test_generator,
    validation_steps = test_generator.samples // BATCH_SIZE,
    verbose = 1
)

model.save('FaceMask_Detection_Model.h5')