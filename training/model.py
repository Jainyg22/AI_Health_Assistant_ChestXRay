import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2


IMAGE_SIZE = (160, 160, 3)
NUM_CLASSES = 4


def build_model():


    # Data Augmentation
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
    ])

    # Pretrained MobileNetV2
    base_model = MobileNetV2(
        input_shape=IMAGE_SIZE,
        include_top=False,
        weights="imagenet"
    )

    # Freeze pretrained layers
    base_model.trainable = True
    for layer in base_model.layers[:-20]:
        layer.trainable = False

    inputs = layers.Input(shape=IMAGE_SIZE)

    x = data_augmentation(inputs)

    x = tf.keras.applications.mobilenet_v2.preprocess_input(
        x * 255.0
    )

    x = base_model(
        x,
        training=False
    )

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dropout(0.30)(x)

    x = layers.Dense(
        512,
        activation="relu"
    )(x)

    x = layers.Dropout(0.30)(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="sigmoid"
    )(x)

    model = models.Model(
        inputs,
        outputs
    )

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=3e-5
        ),

        loss="binary_crossentropy",

        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc")
        ]
    )

    return model