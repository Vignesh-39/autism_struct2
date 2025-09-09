""" Autism Detection from MRI - Quick Test Script (Fixed) """
import os
import numpy as np
import nibabel as nib
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import InputLayer, Input
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

def custom_input_layer(*args, **kwargs):
    if 'batch_shape' in kwargs:
        batch_shape = kwargs.pop('batch_shape')
        if batch_shape and len(batch_shape) > 1:
            kwargs['shape'] = batch_shape[1:]
    return InputLayer(*args, **kwargs)

def load_model_with_fix(model_path):
    try:
        custom_objects = {
            'InputLayer': custom_input_layer,
            'Input': Input
        }
        model = load_model(model_path, custom_objects=custom_objects)
        return model
    except Exception as e1:
        print(f"First attempt failed: {e1}")
        try:
            model = load_model(model_path, compile=False)
            return model
        except Exception as e2:
            print(f"Second attempt failed: {e2}")
            try:
                model = tf.keras.models.load_model(model_path, compile=False)
                return model
            except Exception as e3:
                print(f"All loading attempts failed: {e3}")
                return None

def quick_autism_test(model_path, mri_path):
    print(" QUICK AUTISM TEST")
    print("=" * 50)
    print(f"Model: {os.path.basename(model_path)}")
    print(f"MRI File: {os.path.basename(mri_path)}")
    print("-" * 50)

    try:
        print(" Loading model...")
        model = load_model_with_fix(model_path)
        
        if model is None:
            print(" Failed to load model")
            return None
            
        print(" Model loaded successfully")
        
        try:
            print("\n Model Summary:")
            model.summary()
        except:
            print("Could not display model summary")

        print("\nLoading MRI data...")
        nii_img = nib.load(mri_path)
        mri_data = nii_img.get_fdata()
        print(f"Original shape: {mri_data.shape}")

        if len(mri_data.shape) == 3:
            middle_slice = mri_data[:, :, mri_data.shape[2] // 2]
        elif len(mri_data.shape) == 4:
            middle_slice = mri_data[:, :, mri_data.shape[2] // 2, 0]
        else:
            middle_slice = mri_data[:, :, :, mri_data.shape[-1] // 2].mean(axis=-1)

        print(f"Middle slice shape: {middle_slice.shape}")

        print(" Processing image...")
        slice_img = np.nan_to_num(middle_slice, nan=0.0)
        slice_min, slice_max = np.min(slice_img), np.max(slice_img)
        if slice_max > slice_min:
            slice_img = 255 * (slice_img - slice_min) / (slice_max - slice_min)

        slice_img = cv2.resize(slice_img.astype(np.float32), (128, 128))
        slice_img_uint8 = slice_img.astype(np.uint8)
        slice_img = cv2.equalizeHist(slice_img_uint8).astype(np.float32)
        slice_img = slice_img / 255.0

        input_data = np.expand_dims(slice_img, axis=0)
        input_data = np.expand_dims(input_data, axis=-1)
        print(f"Input data shape: {input_data.shape}")

        print("Running model prediction...")
        try:
            prediction = model.predict(input_data, verbose=0)
            print(f"Raw prediction shape: {prediction.shape}")
            print(f"Raw prediction values: {prediction}")
            
            if len(prediction.shape) == 2 and prediction.shape[1] == 1:
                prediction_prob = prediction[0][0]
            elif len(prediction.shape) == 2 and prediction.shape[1] == 2:
                prediction_prob = prediction[0][1]
            elif len(prediction.shape) == 1:
                prediction_prob = prediction[0]
            else:
                prediction_prob = np.max(prediction)
                
        except Exception as pred_error:
            print(f"Prediction error: {pred_error}")
            return None

        if hasattr(prediction_prob, 'item'):
            prediction_prob = prediction_prob.item()

        threshold = 0.5
        if prediction_prob > threshold:
            result = "AUTISM DETECTED"
            confidence = prediction_prob * 100
        else:
            result = "NO AUTISM DETECTED"
            confidence = (1 - prediction_prob) * 100

        print("\n RESULT:")
        print(f"Prediction: {result}")
        print(f"Confidence: {confidence:.1f}%")
        print(f"Autism Probability: {prediction_prob * 100:.1f}%")

        try:
            plt.figure(figsize=(12, 5))
            
            plt.subplot(1, 2, 1)
            plt.imshow(middle_slice, cmap='gray')
            plt.title("Original MRI Slice")
            plt.axis('off')
            plt.colorbar()

            plt.subplot(1, 2, 2)
            plt.imshow(slice_img, cmap='gray')
            plt.title(f"Processed Slice\n{result}\nConfidence: {confidence:.1f}%")
            plt.axis('off')
            plt.colorbar()
            
            plt.tight_layout()
            plt.show()
        except Exception as plot_error:
            print(f"Plotting error: {plot_error}")

        return {
            "prediction": result,
            "confidence": confidence,
            "autism_probability": prediction_prob * 100,
            "raw_prediction": float(prediction_prob)
        }

    except Exception as e:
        print(f" Error: {e}")
        import traceback
        traceback.print_exc()
        return None

def verify_files(model_path, mri_path):
    issues = []
    
    if not os.path.exists(model_path):
        issues.append(f"Model file not found: {model_path}")
    else:
        print(f" Model file found: {model_path}")
        
    if not os.path.exists(mri_path):
        issues.append(f"MRI file not found: {mri_path}")
    else:
        print(f" MRI file found: {mri_path}")  # Fixed here
    
    return issues

if __name__ == "__main__":
    MODEL_PATH = "D:/autism_struct2/best_autism_model.h5"
    MRI_PATH = "Autism/autistic/bc29170median.nii"
    
    print("Starting Autism Detection Test")
    print("=" * 60)
    
    issues = verify_files(MODEL_PATH, MRI_PATH)
    
    if issues:
        print(" Issues found:")

        for issue in issues:
            print(f"   - {issue}")
        print("\n Please check your file paths and try again.")
    else:
        result = quick_autism_test(MODEL_PATH, MRI_PATH)
        
        if result:
            print("\n Prediction completed successfully!")
            print(f" Final Result: {result['prediction']}")
            print(f"Confidence: {result['confidence']:.1f}%")
        else:
            print("\n Prediction failed.")
            
    print("\n" + "=" * 60)
    print("Test completed")
