import cv2
import numpy as np
import tensorflow as tf

def get_last_conv_layer(model):
    """Automatically finds the last Conv2D layer in the model."""
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    # Fallback to name search
    for layer in reversed(model.layers):
        if "conv" in layer.name.lower():
            return layer.name
    raise ValueError("No convolutional layer found in the model.")

def generate_gradcam(model, img_array, last_conv_layer_name, class_idx):
    """Generates the Grad-CAM heatmap for a specific class index."""
    grad_model = tf.keras.models.Model(
        inputs=[model.inputs],
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        # Loss is the score for the target class
        loss = predictions[:, class_idx]

    # Gradient of the loss with respect to the output feature map of the last conv layer
    grads = tape.gradient(loss, conv_outputs)

    # Mean intensity of the gradient over each feature map channel
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Multiply each channel in the feature map by 'how important this channel is'
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # ReLU activation to keep only features that have a positive influence on the class
    heatmap = heatmap.numpy() if hasattr(heatmap, "numpy") else heatmap
    heatmap = np.maximum(heatmap, 0)
    
    # Avoid division by zero
    heatmap /= (np.max(heatmap) + 1e-8)
    return heatmap

def overlay_heatmap(original_img_path, heatmap, output_path, alpha=0.6, beta=0.5):
    """Overlays the Grad-CAM heatmap on the original CT scan with clinical-grade visual clarity."""
    img = cv2.imread(original_img_path)
    if img is None:
        raise FileNotFoundError(f"Original image not found at {original_img_path}")

    # Resize heatmap to match the original scan dimensions
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
    # Apply exponential boost for visual contrast in highly activated regions
    heatmap_boosted = np.power(heatmap_resized, 1.8)
    heatmap_uint8 = np.uint8(255 * heatmap_boosted)

    # Create a soft threshold mask to hide low activation noise
    heatmap_uint8[heatmap_uint8 < 60] = 0

    # Convert heatmap to jet color scale
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    # Mask out background regions (highly dark areas outside the patient's body on CT)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, patient_mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    patient_mask = cv2.GaussianBlur(patient_mask, (7, 7), 0)
    colored_heatmap = cv2.bitwise_and(colored_heatmap, colored_heatmap, mask=patient_mask)

    # Superimpose heatmap with the original chest scan
    superimposed_img = cv2.addWeighted(img, alpha, colored_heatmap, beta, 0)
    
    # Save the resulting clinical visual explanation
    cv2.imwrite(output_path, superimposed_img)
    return output_path