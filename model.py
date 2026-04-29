import tensorflow as tf
from tensorflow.keras import applications, Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam

def build_transfer_model(base_model_fn, image_size, num_classes):
    # Load pre-trained brain without the final classification layer
    base_model = base_model_fn(include_top=False, weights='imagenet', input_shape=(image_size, image_size, 3))
    base_model.trainable = False  # Freeze base weights
    
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer=Adam(),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def get_all_models(image_size, num_classes):
    return {
        "VGG16": build_transfer_model(applications.VGG16, image_size, num_classes),
        "ResNet50": build_transfer_model(applications.ResNet50, image_size, num_classes),
        "MobileNetV2": build_transfer_model(applications.MobileNetV2, image_size, num_classes),
        "DenseNet121": build_transfer_model(applications.DenseNet121, image_size, num_classes),
        "InceptionV3": build_transfer_model(applications.InceptionV3, image_size, num_classes),
        "EfficientNetB0": build_transfer_model(applications.EfficientNetB0, image_size, num_classes),
        "Xception": build_transfer_model(applications.Xception, image_size, num_classes)
    }