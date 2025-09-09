# Complete Autism Detection System using MRI Images - FIXED VERSION
# Author: AI Assistant
# Description: Deep Learning model for early-stage autism detection

import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import cv2
import warnings
import glob
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class AutismMRIDetector:
    def __init__(self, img_size=(128, 128)):
        self.img_size = img_size
        self.model = None
        self.history = None
        self.class_weights = None
        
    def load_and_preprocess_data(self, data_path):
        """
        Load and preprocess MRI data from .nii files
        """
        print("Loading and preprocessing MRI data...")
        print(f"Dataset path: {data_path}")
        
        # Define paths using os.path.join for cross-platform compatibility
        autism_path = os.path.join(data_path, 'autistic')
        non_autism_path = os.path.join(data_path, 'non-autistic')
        
        print(f"Autism folder path: {autism_path}")
        print(f"Non-autism folder path: {non_autism_path}")
        
        # Check if paths exist
        if not os.path.exists(autism_path):
            print(f"ERROR: Autism folder not found at {autism_path}")
        if not os.path.exists(non_autism_path):
            print(f"ERROR: Non-autism folder not found at {non_autism_path}")
        
        images = []
        labels = []
        
        # Load Autism cases
        if os.path.exists(autism_path):
            # Use glob to find .nii files (including .nii.gz)
            autism_files = glob.glob(os.path.join(autism_path, "*.nii*"))
            print(f"Found {len(autism_files)} autism MRI files")
            
            if len(autism_files) > 0:
                print("Sample autism files:")
                for i, file in enumerate(autism_files[:3]):  # Show first 3 files
                    print(f"  {i+1}. {os.path.basename(file)}")
            
            for file_path in autism_files:
                try:
                    print(f"Processing autism file: {os.path.basename(file_path)}")
                    # Load .nii file
                    nii_img = nib.load(file_path)
                    img_data = nii_img.get_fdata()
                    print(f"  Image shape: {img_data.shape}")
                    
                    # Extract multiple slices for better representation
                    slices = self.extract_relevant_slices(img_data)
                    print(f"  Extracted {len(slices)} slices")
                    
                    for slice_img in slices:
                        processed_slice = self.preprocess_slice(slice_img)
                        if processed_slice is not None:
                            images.append(processed_slice)
                            labels.append(1)  # Autism = 1
                    
                    print(f"  Successfully processed")
                            
                except Exception as e:
                    print(f"Error processing {os.path.basename(file_path)}: {e}")
                    continue
        
        # Load Non-Autism cases
        if os.path.exists(non_autism_path):
            # Use glob to find .nii files (including .nii.gz)
            non_autism_files = glob.glob(os.path.join(non_autism_path, "*.nii*"))
            print(f"Found {len(non_autism_files)} non-autism MRI files")
            
            if len(non_autism_files) > 0:
                print("Sample non-autism files:")
                for i, file in enumerate(non_autism_files[:3]):  # Show first 3 files
                    print(f"  {i+1}. {os.path.basename(file)}")
            
            for file_path in non_autism_files:
                try:
                    print(f"Processing non-autism file: {os.path.basename(file_path)}")
                    # Load .nii file
                    nii_img = nib.load(file_path)
                    img_data = nii_img.get_fdata()
                    print(f"  Image shape: {img_data.shape}")
                    
                    # Extract multiple slices for better representation
                    slices = self.extract_relevant_slices(img_data)
                    print(f"  Extracted {len(slices)} slices")
                    
                    for slice_img in slices:
                        processed_slice = self.preprocess_slice(slice_img)
                        if processed_slice is not None:
                            images.append(processed_slice)
                            labels.append(0)  # Non-Autism = 0
                    
                    print(f"  Successfully processed")
                            
                except Exception as e:
                    print(f"Error processing {os.path.basename(file_path)}: {e}")
                    continue
        
        if len(images) == 0:
            print("\nDEBUG INFO:")
            print(f"Current working directory: {os.getcwd()}")
            print(f"Dataset path exists: {os.path.exists(data_path)}")
            if os.path.exists(data_path):
                print(f"Contents of dataset folder: {os.listdir(data_path)}")
            if os.path.exists(autism_path):
                print(f"Contents of autism folder: {os.listdir(autism_path)}")
            if os.path.exists(non_autism_path):
                print(f"Contents of non-autism folder: {os.listdir(non_autism_path)}")
            
            raise ValueError("No images were loaded. Please check your data path and file formats.")
        
        # Convert to numpy arrays
        X = np.array(images)
        y = np.array(labels)
        
        # Add channel dimension for CNN
        if len(X.shape) == 3:
            X = np.expand_dims(X, axis=-1)
        
        print(f"\nSuccessfully loaded {len(X)} images with shape {X.shape}")
        print(f"Class distribution - Autism: {np.sum(y)}, Non-Autism: {len(y) - np.sum(y)}")
        
        return X, y
    
    def extract_relevant_slices(self, img_data, num_slices=5):
        """
        Extract relevant slices from 3D MRI volume
        """
        slices = []
        
        # Get dimensions
        if len(img_data.shape) == 3:
            depth = img_data.shape[2]
        else:
            depth = img_data.shape[-1]
        
        # Extract slices from middle portion (most informative)
        start_idx = max(0, depth // 4)
        end_idx = min(depth, 3 * depth // 4)
        
        if end_idx <= start_idx:
            # If depth is too small, just use middle slice
            slice_indices = [depth // 2]
        else:
            # Select evenly spaced slices
            slice_indices = np.linspace(start_idx, end_idx-1, min(num_slices, end_idx-start_idx), dtype=int)
        
        for idx in slice_indices:
            if len(img_data.shape) == 3:
                slice_img = img_data[:, :, idx]
            else:
                slice_img = img_data[:, :, :, idx].mean(axis=-1)  # Average across last dimension if 4D
            
            slices.append(slice_img)
        
        return slices
    
    def preprocess_slice(self, slice_img):
        """
        Preprocess individual MRI slice
        """
        try:
            # Handle NaN values
            slice_img = np.nan_to_num(slice_img, nan=0.0)
            
            # Skip if slice is mostly empty
            if np.sum(slice_img) < 100:
                return None
            
            # Normalize to 0-255 range
            slice_img = slice_img.astype(np.float32)
            slice_min, slice_max = np.min(slice_img), np.max(slice_img)
            
            if slice_max > slice_min:
                slice_img = 255 * (slice_img - slice_min) / (slice_max - slice_min)
            else:
                slice_img = np.zeros_like(slice_img)
            
            # Resize to target size
            slice_img = cv2.resize(slice_img, self.img_size)
            
            # Apply histogram equalization for better contrast
            slice_img = cv2.equalizeHist(slice_img.astype(np.uint8)).astype(np.float32)
            
            # Normalize to 0-1 range
            slice_img = slice_img / 255.0
            
            return slice_img
            
        except Exception as e:
            print(f"Error in preprocessing slice: {e}")
            return None
    
    def create_model(self):
        """
        Create CNN model for binary classification
        """
        model = Sequential([
            # First Convolutional Block
            Conv2D(32, (3, 3), activation='relu', input_shape=(*self.img_size, 1)),
            BatchNormalization(),
            Conv2D(32, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            # Second Convolutional Block
            Conv2D(64, (3, 3), activation='relu'),
            BatchNormalization(),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            # Third Convolutional Block
            Conv2D(128, (3, 3), activation='relu'),
            BatchNormalization(),
            Conv2D(128, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            # Fourth Convolutional Block
            Conv2D(256, (3, 3), activation='relu'),
            BatchNormalization(),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            # Fully Connected Layers
            Flatten(),
            Dense(512, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            Dense(256, activation='relu'),
            BatchNormalization(),
            Dropout(0.5),
            Dense(1, activation='sigmoid')  # Binary classification
        ])
        
        return model
    
    def train_model(self, X, y, validation_split=0.2, epochs=100, batch_size=32):
        """
        Train the CNN model
        """
        print("Preparing for training...")
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=42, stratify=y
        )
        
        print(f"Training set: {len(X_train)} samples")
        print(f"Validation set: {len(X_val)} samples")
        print(f"Training class distribution - Autism: {np.sum(y_train)}, Non-Autism: {len(y_train) - np.sum(y_train)}")
        
        # Calculate class weights to handle imbalance
        unique_classes = np.unique(y_train)
        self.class_weights = compute_class_weight(
            'balanced', classes=unique_classes, y=y_train
        )
        class_weight_dict = {i: self.class_weights[i] for i in range(len(unique_classes))}
        
        print(f"Class weights: {class_weight_dict}")
        
        # Create model
        self.model = self.create_model()
        
        # Compile model with appropriate metrics
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        print(self.model.summary())
        
        # Data augmentation
        train_datagen = ImageDataGenerator(
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1,
            fill_mode='nearest'
        )
        
        val_datagen = ImageDataGenerator()
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                'best_autism_model.h5',
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Train model
        print("Starting training...")
        self.history = self.model.fit(
            train_datagen.flow(X_train, y_train, batch_size=batch_size),
            steps_per_epoch=len(X_train) // batch_size,
            epochs=epochs,
            validation_data=val_datagen.flow(X_val, y_val, batch_size=batch_size),
            validation_steps=len(X_val) // batch_size,
            class_weight=class_weight_dict,
            callbacks=callbacks,
            verbose=1
        )
        
        return X_val, y_val
    
    def evaluate_model(self, X_val, y_val):
        """
        Evaluate model performance
        """
        print("\nEvaluating model...")
        
        # Predictions
        y_pred_prob = self.model.predict(X_val)
        y_pred = (y_pred_prob > 0.5).astype(int).flatten()
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_val, y_pred, target_names=['Non-Autism', 'Autism']))
        
        # Confusion Matrix
        cm = confusion_matrix(y_val, y_pred)
        
        plt.figure(figsize=(15, 5))
        
        # Plot confusion matrix
        plt.subplot(1, 3, 1)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Non-Autism', 'Autism'],
                   yticklabels=['Non-Autism', 'Autism'])
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        # Plot training history
        plt.subplot(1, 3, 2)
        plt.plot(self.history.history['loss'], label='Training Loss')
        plt.plot(self.history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.subplot(1, 3, 3)
        plt.plot(self.history.history['accuracy'], label='Training Accuracy')
        plt.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        plt.tight_layout()
        plt.show()
        
        # ROC Curve
        fpr, tpr, _ = roc_curve(y_val, y_pred_prob)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend(loc="lower right")
        plt.show()
    
    def predict_single_image(self, image_path, threshold=0.5):
        """
        Predict autism for a single MRI image
        """
        try:
            # Load and preprocess the image
            nii_img = nib.load(image_path)
            img_data = nii_img.get_fdata()
            
            # Extract slices
            slices = self.extract_relevant_slices(img_data, num_slices=1)
            processed_slice = self.preprocess_slice(slices[0])
            
            if processed_slice is None:
                return None, 0.0
            
            # Prepare for prediction
            img_array = np.expand_dims(processed_slice, axis=0)
            img_array = np.expand_dims(img_array, axis=-1)
            
            # Make prediction
            prediction_prob = self.model.predict(img_array)[0][0]
            prediction = "Autism" if prediction_prob > threshold else "Non-Autism"
            confidence = prediction_prob if prediction_prob > 0.5 else 1 - prediction_prob
            
            return prediction, confidence * 100
            
        except Exception as e:
            print(f"Error in prediction: {e}")
            return None, 0.0
    
    def save_model(self, filepath='autism_detection_model.h5'):
        """
        Save the trained model
        """
        if self.model:
            self.model.save(filepath)
            print(f"Model saved to {filepath}")
        else:
            print("No model to save!")
    
    def load_model(self, filepath):
        """
        Load a pre-trained model
        """
        try:
            self.model = load_model(filepath)
            print(f"Model loaded from {filepath}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

# Usage Example - FIXED FOR YOUR SETUP
def main():
    # Initialize detector
    detector = AutismMRIDetector(img_size=(128, 128))
    
    # Data path - using relative path from your project folder
    # Since your script is in autism_struct2 and dataset is also in autism_struct2/Autism
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = current_dir  # Assuming script is in autism_struct2
    data_path = os.path.join(project_dir, "Autism")
    
    # Alternative: you can also use absolute path
    # data_path = r"D:\autism_struct2\Autism"
    
    print(f"Script location: {current_dir}")
    print(f"Dataset path: {data_path}")
    
    try:
        # Load and preprocess data
        X, y = detector.load_and_preprocess_data(data_path)
        
        # Train model
        X_val, y_val = detector.train_model(X, y, epochs=50, batch_size=16)
        
        # Evaluate model
        detector.evaluate_model(X_val, y_val)
        
        # Save model
        detector.save_model('final_autism_model.h5')
        
        # Example prediction on a single image
        # single_image_path = "/path/to/single/mri/image.nii"
        # prediction, confidence = detector.predict_single_image(single_image_path)
        # print(f"Prediction: {prediction} (Confidence: {confidence:.2f}%)")
        
    except Exception as e:
        print(f"Error in main execution: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

# Additional utility functions

def debug_dataset_structure(base_path):
    """
    Debug function to check dataset structure
    """
    print("=== DATASET STRUCTURE DEBUG ===")
    print(f"Base path: {base_path}")
    print(f"Base path exists: {os.path.exists(base_path)}")
    
    if os.path.exists(base_path):
        print(f"Contents: {os.listdir(base_path)}")
        
        autism_path = os.path.join(base_path, 'autistic')
        non_autism_path = os.path.join(base_path, 'non-autistic')
        
        print(f"\nAutism path: {autism_path}")
        print(f"Autism path exists: {os.path.exists(autism_path)}")
        if os.path.exists(autism_path):
            autism_files = glob.glob(os.path.join(autism_path, "*.nii*"))
            print(f"Autism files found: {len(autism_files)}")
            if autism_files:
                print("Sample files:", autism_files[:3])
        
        print(f"\nNon-autism path: {non_autism_path}")
        print(f"Non-autism path exists: {os.path.exists(non_autism_path)}")
        if os.path.exists(non_autism_path):
            non_autism_files = glob.glob(os.path.join(non_autism_path, "*.nii*"))
            print(f"Non-autism files found: {len(non_autism_files)}")
            if non_autism_files:
                print("Sample files:", non_autism_files[:3])

def visualize_mri_slice(nii_path, slice_idx=None):
    """
    Utility function to visualize MRI slices
    """
    nii_img = nib.load(nii_path)
    img_data = nii_img.get_fdata()
    
    if slice_idx is None:
        slice_idx = img_data.shape[2] // 2
    
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.imshow(img_data[:, :, slice_idx], cmap='gray')
    plt.title(f'Original Slice {slice_idx}')
    plt.axis('off')
    
    # Apply preprocessing
    detector = AutismMRIDetector()
    processed = detector.preprocess_slice(img_data[:, :, slice_idx])
    
    plt.subplot(1, 2, 2)
    plt.imshow(processed, cmap='gray')
    plt.title('Preprocessed Slice')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def analyze_dataset_distribution(data_path):
    """
    Analyze the distribution of the dataset
    """
    autism_path = os.path.join(data_path, 'autistic')
    non_autism_path = os.path.join(data_path, 'non-autistic')
    
    autism_count = len(glob.glob(os.path.join(autism_path, "*.nii*"))) if os.path.exists(autism_path) else 0
    non_autism_count = len(glob.glob(os.path.join(non_autism_path, "*.nii*"))) if os.path.exists(non_autism_path) else 0
    
    print(f"Dataset Distribution:")
    print(f"Autism cases: {autism_count}")
    print(f"Non-Autism cases: {non_autism_count}")
    print(f"Total: {autism_count + non_autism_count}")
    if autism_count + non_autism_count > 0:
        print(f"Class balance ratio: {autism_count/(autism_count + non_autism_count):.2f}")
    
    # Visualize distribution
    if autism_count + non_autism_count > 0:
        plt.figure(figsize=(8, 6))
        labels = ['Non-Autism', 'Autism']
        sizes = [non_autism_count, autism_count]
        colors = ['lightblue', 'lightcoral']
        
        plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        plt.title('Dataset Class Distribution')
        plt.axis('equal')
        plt.show()

# Quick test function
def test_dataset_loading():
    """
    Quick test to see if dataset can be loaded
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, "Autism")
    
    print("=== QUICK DATASET TEST ===")
    debug_dataset_structure(data_path)
    analyze_dataset_distribution(data_path)

# Uncomment the line below to run the test
# test_dataset_loading()