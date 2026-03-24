import numpy as np
import tensorflow as tf
import cv2
import matplotlib.cm as cm

def get_img_array(img_path, size):
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=size)
    array = tf.keras.preprocessing.image.img_to_array(img)
    array = np.expand_dims(array, axis=0)
    return array

def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    """
    Generates a Grad-CAM heatmap for the target prediction.
    """
    # Create a model that maps the input image to the activations of the last conv layer
    # as well as the output predictions
    try:
        grad_model = tf.keras.models.Model(
            inputs=[model.inputs], 
            outputs=[model.get_layer(last_conv_layer_name).output, model.output]
        )
    except ValueError as e:
        print(f"Layer {last_conv_layer_name} not found. Skipping Grad-CAM.")
        return None

    # Compute the gradient of the top predicted class for our input image
    # with respect to the activations of the last conv layer
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        # For a binary output (sigmoid), the prediction is just preds[0]
        # We compute gradients of the prediction w.r.t the conv layer output
        class_channel = preds[0]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    
    if grads is None:
        return None

    # Average gradients spatially
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    last_conv_layer_output = last_conv_layer_output[0]
    
    # Weigh the feature maps by the gradients
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def save_and_display_gradcam(img_path, heatmap, cam_path="cam.jpg", alpha=0.4):
    """
    Overlays the Grad-CAM heatmap on the original image and saves it.
    """
    img = cv2.imread(img_path)
    if img is None:
        return None
        
    if heatmap is None:
        # If heatmap failed, just save original image
        cv2.imwrite(cam_path, img)
        return cam_path
        
    # Rescale heatmap to 0-255
    heatmap = np.uint8(255 * heatmap)
    
    # Use jet colormap to colorize heatmap
    jet = cm.get_cmap("jet")
    
    # Fetch RGB values
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]
    
    # Resize the heatmap to match original image
    jet_heatmap = cv2.resize(jet_heatmap, (img.shape[1], img.shape[0]))
    jet_heatmap = tf.keras.preprocessing.image.array_to_img(jet_heatmap)
    jet_heatmap = np.array(jet_heatmap)
    
    # Superimpose heatmap
    superimposed_img = cv2.addWeighted(img, 1 - alpha, jet_heatmap, alpha, 0)
    
    # Save image
    cv2.imwrite(cam_path, superimposed_img)
    return cam_path
