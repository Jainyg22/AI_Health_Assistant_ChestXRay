import os
import tensorflow as tf
import pandas as pd

# Configuration
IMAGE_SIZE = (160, 160)
BATCH_SIZE = 32

IMAGE_DIR = os.path.join(
    "data",
    "images",
    "images_normalized"
)

LABEL_COLUMNS = [
    "pneumonia",
    "pleural_effusion",
    "pneumothorax",
    "atelectasis"
]


# Load CSV
def load_dataframe(csv_path):
    return pd.read_csv(csv_path)


# Image Loader
def load_image(filename, labels):

    image_path = tf.strings.join(
        [IMAGE_DIR, filename],
        separator=os.sep
    )

    image = tf.io.read_file(image_path)

    image = tf.image.decode_png(
        image,
        channels=3
    )

    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    image = image / 255.0

    return image, labels


# Dataset Builder
def create_dataset(csv_path, training=True):

    df = load_dataframe(csv_path)
    filenames = df["filename"].values
    labels = df[LABEL_COLUMNS].values.astype("float32")

    dataset = tf.data.Dataset.from_tensor_slices(
        (filenames, labels)
    )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )
    dataset = dataset.apply(tf.data.experimental.ignore_errors())

    if training:

        dataset = dataset.shuffle(
        buffer_size=len(df),
        reshuffle_each_iteration=True
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.cache()
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset