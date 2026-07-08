import tensorflow as tf
from tensorflow.keras import layers, models
import os
import glob
import numpy as np
import json

# Global definitions
BINS_OFFSET = 5
BINS_LIMIT = 48
PEOPLE_THRESHOLD = 0.75 # 0.5 / 0.65 / 0.7 / 0.75

def get_decluttered_data(raw_data, alpha=0.05):
    """
    EMA Decluttering of data with the given alpha
    """
    # Extract CIR, discard the first 5 bins and after 48th bin (room limit)
    radar_cir_iq = raw_data['radar_cir_iq'][:, :, :, BINS_OFFSET:BINS_LIMIT, :]
    T = raw_data['timestamps'].shape[0]
    
    # Complex CIR
    complex_cir = radar_cir_iq[..., 0] + 1j * radar_cir_iq[..., 1]
    
    # Decluttering: y_t = alpha * x_t + (1 - alpha) * y_{t-1}
    background = complex_cir[0].astype(np.complex64).copy()
    decluttered = np.empty_like(complex_cir, dtype=np.complex64)
    for t in range(T):
        background = alpha * complex_cir[t] + (1 - alpha) * background
        decluttered[t] = complex_cir[t] - background
        
    # Reshape for the model: collapse 6 radars and 3 antennas into a single spatial dimension of 18: (T, 18, 43)
    decluttered = decluttered.reshape(T, 18, BINS_LIMIT-BINS_OFFSET)
    return decluttered

def get_labels(raw_data):
    """
    Format labels
    """
    # Prepare labels: (x, y, confidence)
    people_xy = raw_data['people_xy']
    people_mask = raw_data['people_mask'].astype(np.float32) 
    mask_expanded = np.expand_dims(people_mask, axis=-1)
    
    # Resulting labels shape: (T, 4, 3)
    labels = np.concatenate([people_xy, mask_expanded], axis=-1)
    return labels

def load_and_split_dataset(data_dir, alpha=0.05, val_split=0.2):
    """
    Finds all .npz files and splits them into training and validation sets
    """
    # Get all acquisition windows (file paths)
    file_paths = glob.glob(os.path.join(data_dir, "*.npz"))
    file_paths.sort() # Ensure consistent ordering for reproducibility
    
    # Calculate how many files to use for validation
    num_files = len(file_paths)
    num_val = int(num_files * val_split)
    num_train = num_files - num_val
    
    # Get training and validation file paths
    train_files = file_paths[:num_train]
    val_files = file_paths[num_train:]
    
    # Build training dataset
    X_train_list, y_train_list = [], []
    for f in train_files:
        raw_data = np.load(f)
        X_train_list.append(get_decluttered_data(raw_data, alpha))
        y_train_list.append(get_labels(raw_data))
        
    # Build validation dataset    
    X_val_list, y_val_list = [], []
    for f in val_files:
        raw_data = np.load(f)
        X_val_list.append(get_decluttered_data(raw_data, alpha))
        y_val_list.append(get_labels(raw_data))
        
    # Concatenate all windows along the time (frame) dimension (build one dataset with all acquisition windows)
    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    
    return (X_train, y_train), (np.array(X_val_list), np.array(y_val_list))

def load_and_split_dataset(data_dir, alpha=0.05, val_windows={19, 20, 21, 23}):
    """
    Finds all .npz files and splits them into training and validation sets
    """
    # Get all acquisition windows (file paths)
    file_paths = glob.glob(os.path.join(data_dir, "*.npz"))
    file_paths.sort() # Ensure consistent ordering for reproducibility
    
    # Get training and validation file paths
    train_files = []
    val_files = []

    for file_path in file_paths:
        # Split by '_' and get the last part: '000019.npz'
        # Split by '.' and get the first part: '000019'
        # Convert to integer: 19
        file_num = int(file_path.split('_')[-1].split('.')[0])
        
        if file_num in val_windows:
            val_files.append(file_path)
        else:
            train_files.append(file_path)
    
    # Build training dataset
    X_train_list, y_train_list = [], []
    for f in train_files:
        raw_data = np.load(f)
        X_train_list.append(get_decluttered_data(raw_data, alpha))
        y_train_list.append(get_labels(raw_data))
        
    # Build validation dataset    
    X_val_list, y_val_list = [], []
    for f in val_files:
        raw_data = np.load(f)
        X_val_list.append(get_decluttered_data(raw_data, alpha))
        y_val_list.append(get_labels(raw_data))
        
    # Concatenate all windows along the time (frame) dimension (build one dataset with all acquisition windows)
    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    
    return (X_train, y_train), (np.array(X_val_list), np.array(y_val_list))

def custom_loss(y_true, y_pred):
    """
    Custom Loss for counting Coordinate Loss (accuracy on localization) 
    and Confidence Loss (accuracy on people presence)

    y_true shape: (_, 4, 3) -> [x, y, mask]
    y_pred shape: (_, 4, 3) -> [x, y, confidence]
    """
    # Extract ground truth and predictions
    y_true_coords = y_true[..., :2] 
    mask = y_true[..., 2]            
    
    y_pred_coords = y_pred[..., :2] 
    y_pred_conf = y_pred[..., 2] 
    
    # Coordinate Loss (masked mean squared error)
    squared_diff = tf.square(y_true_coords - y_pred_coords)
    mse_per_person = tf.reduce_sum(squared_diff, axis=-1) # sum x and y errors to get a single error value per slot
    
    # Multiply the error by the mask (if mask is 0, the error becomes 0)
    masked_mse = mse_per_person * mask 
    
    # Average the coordinate loss across the batch
    coord_loss = tf.reduce_mean(masked_mse)
    
    # Confidence Loss (Binary Cross-Entropy)
    # (this teaches the network to output 1 for real people and 0 for empty slots)
    bce = tf.keras.losses.BinaryCrossentropy(from_logits=False)
    conf_loss = bce(mask, y_pred_conf)
    
    # Total Loss (we might weight them)
    total_loss = coord_loss + conf_loss
    
    return total_loss
class WeightedCustomLoss(tf.keras.losses.Loss):
    def __init__(self, coord_weight=1.0, conf_weight=1.0, name="custom_loss", **kwargs):
        super().__init__(name=name, **kwargs)
        self.coord_weight = coord_weight
        self.conf_weight = conf_weight
        self.bce = tf.keras.losses.BinaryCrossentropy(from_logits=False)

    def call(self, y_true, y_pred):
        # Extract ground truth and predictions
        y_true_coords = y_true[..., :2] 
        mask = y_true[..., 2]            
        y_pred_coords = y_pred[..., :2] 
        y_pred_conf = y_pred[..., 2] 
        
        # Coordinate Loss (masked mean squared error)
        squared_diff = tf.square(y_true_coords - y_pred_coords)
        mse_per_person = tf.reduce_sum(squared_diff, axis=-1) # sum x and y errors to get a single error value per slot
        
        # Multiply the error by the mask (if mask is 0, the error becomes 0)
        masked_mse = mse_per_person * mask 
        
        # Average the coordinate loss across the batch
        coord_loss = tf.reduce_mean(masked_mse)
        
        # Confidence Loss (Binary Cross-Entropy)
        conf_loss = self.bce(mask, y_pred_conf)
        
        return (self.coord_weight * coord_loss) + (self.conf_weight * conf_loss)

    def get_config(self):
        config = super().get_config()
        config.update({
            "coord_weight": self.coord_weight,
            "conf_weight": self.conf_weight,
        })
        return config

def build_model(input_shape):
    # Input layer
    inputs = layers.Input(shape=input_shape)

    # Conv layer with 16@3x3 filters + MaxPooling 2x2
    x = layers.Conv2D(32, kernel_size=(3, 3), padding='same', activation="relu")(inputs)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    # Conv layer with 32@3x3 filters + MaxPooling 2x2
    x = layers.Conv2D(32, kernel_size=(3, 3), padding='same', activation="relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    # Conv layer with 16@3x3 filters + MaxPooling 2x2
    x = layers.Conv2D(64, kernel_size=(3, 3), padding='same', activation="relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    # Flat for classification layer
    x = layers.Flatten()(x)

    # Dense layer of 128 neurons
    x = layers.Dense(128, activation='relu')(x)

    # Predict the (x, y) coordinates for 4 people: 4 * 2 = 8 nodes (linear activation)
    coords_output = layers.Dense(8, activation='linear')(x)
    coords_output = layers.Reshape((4, 2))(coords_output)

    # Predict the confidence for 4 people: 4 nodes (Sigmoid activation forces 0.0 to 1.0)
    conf_output = layers.Dense(4, activation='sigmoid')(x)
    conf_output = layers.Reshape((4, 1))(conf_output)

    # Concatenate them back together to form the (_, 4, 3) shape
    outputs = layers.Concatenate(axis=-1)([coords_output, conf_output])

    model = models.Model(inputs=inputs, outputs=outputs)
    return model

# def build_model(input_shape):
#     # Input layer
#     inputs = layers.Input(shape=input_shape)
    
#     # Standard Conv2D
#     x = layers.Conv2D(64, kernel_size=(3, 3), padding='same')(inputs) # old 16 filters
#     x = layers.BatchNormalization()(x)
#     x = layers.ReLU()(x)
    
#     # Adjusted Pooling for 48 bins
#     # Pooling by 2 reduces the 48 bins down to 24, perfectly preserving symmetry.
#     x = layers.MaxPool2D(pool_size=(1, 2))(x)
    
#     # Depthwise Convolutions
#     x = layers.DepthwiseConv2D(kernel_size=(3, 3), padding='same')(x)
#     x = layers.BatchNormalization()(x)
#     x = layers.ReLU()(x)
#     x = layers.MaxPool2D(pool_size=(2, 2))(x)
    
#     x = layers.DepthwiseConv2D(kernel_size=(3, 3), padding='same')(x)
#     x = layers.BatchNormalization()(x)
#     x = layers.ReLU()(x)
#     x = layers.MaxPool2D(pool_size=(2, 2))(x)
    
#     x = layers.DepthwiseConv2D(kernel_size=(3, 3), padding='same')(x)
#     x = layers.BatchNormalization()(x)
#     x = layers.ReLU()(x)
#     x = layers.MaxPool2D(pool_size=(2, 2))(x)
    
#    # Flatten and Dense layers for coordinate/confidence prediction
#     x = layers.Flatten()(x)
#     x = layers.Dense(128)(x)
#     x = layers.ReLU()(x)
    
#     # Predict the (x, y) coordinates for 4 people: 4 * 2 = 8 nodes (linear activation)
#     coords_output = layers.Dense(8, activation='linear')(x)
#     coords_output = layers.Reshape((4, 2))(coords_output)

#     # Predict the confidence for 4 people: 4 nodes (Sigmoid activation forces 0.0 to 1.0)
#     conf_output = layers.Dense(4, activation='sigmoid')(x)
#     conf_output = layers.Reshape((4, 1))(conf_output)
    
#     # Concatenate them back together to form the (_, 4, 3) shape
#     outputs = layers.Concatenate(axis=-1)([coords_output, conf_output]) 
    
#     model = tf.keras.Model(inputs, outputs)
#     return model

def filter_and_clip_loc(prediction):
    # Filter localization by removing not present people
    localizations = np.array(prediction[prediction[:, 2] > PEOPLE_THRESHOLD])
    localizations = localizations[:, :2] # and just keep localization
            
    # Clip
    localizations[:, 0] = localizations[:, 0].clip(0.0, 4.79)
    localizations[:, 1] = localizations[:, 1].clip(0.0, 7.19)
    
    return localizations

def save_output(output_path, output) :
    with open(output_path, "w") as out_f:
        for t in range(output.shape[0]):
            # Get single frame prediction + drop the batch dimension so we are working with a (4, 3) array
            prediction = (output[t:t+1])[0]
            
            # Handle localizations
            localizations = filter_and_clip_loc(prediction)
            
            # Format output    
            record = {"frame": t, "localizations": localizations.tolist()}
            
            # Write to file
            out_f.write(json.dumps(record) + "\n")