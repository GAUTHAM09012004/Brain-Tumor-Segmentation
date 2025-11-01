
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import cv2
from glob import glob
from sklearn.utils import shuffle
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger, ReduceLROnPlateau, EarlyStopping, TensorBoard
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from unet import build_unet
from metrics import dice_loss, dice_coef

""" Global parameters """
H = 256
W = 256

def create_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def load_dataset(path, split=0.2):
    # If the path contains images/ and masks/ subfolders, use those files
    images_dir = os.path.join(path, "images")
    masks_dir = os.path.join(path, "masks")

    images = []
    masks = []

    if os.path.isdir(images_dir) and os.path.isdir(masks_dir):
        # collect image files
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            images.extend(glob(os.path.join(images_dir, ext)))
        images = sorted(images)

        # collect corresponding mask files
        for ext in ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']:
            masks.extend(glob(os.path.join(masks_dir, ext)))
        masks = sorted(masks)

        # try to match images and masks by filename (ignore extension)
        img_map = {os.path.splitext(os.path.basename(p))[0]: p for p in images}
        mask_map = {os.path.splitext(os.path.basename(p))[0]: p for p in masks}

        paired_images = []
        paired_masks = []
        for key, img_path in img_map.items():
            if key in mask_map:
                paired_images.append(img_path)
                paired_masks.append(mask_map[key])

        images = paired_images
        masks = paired_masks
    else:
        # Fallback: look for image files directly under path and generate simple masks
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            images.extend(glob(os.path.join(path, ext)))
        images = sorted(images)

        masks = []
        for img_path in images:
            # Create a black mask by default
            mask = np.zeros((H, W, 1), dtype=np.float32)
            filename = os.path.basename(img_path).lower()
            if filename.startswith('y') or 'yes' in filename:
                mask = np.ones((H, W, 1), dtype=np.float32)
            masks.append(mask)

    # split can be a float fraction
    split_size = split

    # perform splits
    train_x, valid_x, train_y, valid_y = train_test_split(images, masks, test_size=split_size, random_state=42)
    train_x, test_x, train_y, test_y = train_test_split(train_x, train_y, test_size=split_size, random_state=42)

    return (train_x, train_y), (valid_x, valid_y), (test_x, test_y)

def read_image(path):
    path = path.decode()
    x = cv2.imread(path, cv2.IMREAD_COLOR)
    x = cv2.resize(x, (W, H))
    x = x / 255.0
    x = x.astype(np.float32)
    return x

def read_mask(mask_array):
    return mask_array

def read_mask_file(path):
    path = path.decode()
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    m = cv2.resize(m, (W, H))
    m = m / 255.0
    m = m.astype(np.float32)
    m = np.expand_dims(m, axis=-1)
    return m

def tf_parse(x, y):
    def _parse(x, y):
        x = read_image(x)
        y = read_mask(y)
        return x, y

    x, y = tf.numpy_function(_parse, [x, y], [tf.float32, tf.float32])
    x.set_shape([H, W, 3])
    y.set_shape([H, W, 1])
    return x, y

def tf_dataset(X, Y, batch=2):
    dataset = tf.data.Dataset.from_tensor_slices((X, Y))

    # detect whether Y contains file paths (strings) or numpy arrays
    is_mask_path = False
    try:
        if len(Y) > 0 and isinstance(Y[0], str):
            is_mask_path = True
    except Exception:
        is_mask_path = False

    if is_mask_path:
        dataset = dataset.map(
            lambda x, y: (tf.numpy_function(read_image, [x], tf.float32), tf.numpy_function(read_mask_file, [y], tf.float32)),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        dataset = dataset.map(
            lambda x, y: (tf.numpy_function(read_image, [x], tf.float32), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    dataset = dataset.map(lambda x, y: (tf.ensure_shape(x, [H, W, 3]), tf.ensure_shape(y, [H, W, 1])))
    dataset = dataset.batch(batch)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset

if __name__ == "__main__":
    """ Seeding """
    np.random.seed(42)
    tf.random.set_seed(42)

    """ Directory for storing files """
    create_dir("files")

    """ Hyperparameters """
    batch_size = 16
    lr = 1e-4
    # default number of epochs; can be overridden by setting the EPOCHS environment variable
    try:
        num_epochs = int(os.getenv("EPOCHS", "50"))
    except ValueError:
        num_epochs = 50
    model_path = os.path.join("files", "model.h5")
    csv_path = os.path.join("files", "log.csv")

    """ Dataset """
    # Allow overriding dataset location via DATASET_PATH environment variable
    dataset_path = os.getenv("DATASET_PATH", "dataset")
    (train_x, train_y), (valid_x, valid_y), (test_x, test_y) = load_dataset(dataset_path)

    print(f"Train: {len(train_x)} - {len(train_y)}")
    print(f"Valid: {len(valid_x)} - {len(valid_y)}")
    print(f"Test : {len(test_x)} - {len(test_y)}")

    train_dataset = tf_dataset(train_x, train_y, batch=batch_size)
    valid_dataset = tf_dataset(valid_x, valid_y, batch=batch_size)

    """ Model """

    model = build_unet((H, W, 3))
    model.compile(loss=dice_loss, optimizer=Adam(lr), metrics=[dice_coef])

    callbacks = [
        ModelCheckpoint(model_path, verbose=1, save_best_only=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=5, min_lr=1e-7, verbose=1),
        CSVLogger(csv_path),
        EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=False),
    ]

    model.fit(
        train_dataset,
        epochs=num_epochs,
        validation_data=valid_dataset,
        callbacks=callbacks
    )
