import os
import numpy as np
import tensorflow as tf
from core.forensics import ForensicsDetector
from core.explainability import get_img_array, make_gradcam_heatmap, save_and_display_gradcam
from utils.logger import logger
from config import Config

class HybridDetector:
    def __init__(self):
        self.cnn_model = None
        self.forensics = ForensicsDetector()
        self.load_model()
        
    def load_model(self):
        """Loads the pre-trained CNN model. If not found, uses a mock model for testing out of the box."""
        if os.path.exists(Config.MODEL_PATH):
            try:
                self.cnn_model = tf.keras.models.load_model(Config.MODEL_PATH)
                logger.info("Successfully loaded CNN model.")
            except Exception as e:
                logger.error(f"Error loading model: {e}")
        else:
            logger.warning(f"Model not found at {Config.MODEL_PATH}. Using mock CNN fallback for development.")
            self.cnn_model = None

    def _mock_predict(self, image_path):
        """A simple hash-based mock predictor for testing the web app without a 100MB trained model."""
        try:
            size = os.path.getsize(image_path)
            np.random.seed(size)
            return float(np.random.uniform(0.1, 0.9))
        except:
            return 0.5

    def predict_image(self, image_path, generate_heatmap=True):
        """
        Runs the hybrid detection pipeline on a single image.
        Returns a dictionary with scores, verdict, and heatmap path.
        """
        logger.info(f"Processing image: {image_path}")
        
        # 1. CNN Prediction
        cnn_score = 0.5
        heatmap_path = None
        
        if self.cnn_model is not None:
            try:
                img_array = get_img_array(image_path, size=(Config.IMG_HEIGHT, Config.IMG_WIDTH))
                preds = self.cnn_model.predict(img_array)
                cnn_score = float(preds[0][0])
                
                if generate_heatmap:
                    # Dynamically find the last conv layer for Grad-CAM
                    last_conv_layer = [layer.name for layer in self.cnn_model.layers if 'conv' in layer.name.lower()][-1]
                    heatmap = make_gradcam_heatmap(img_array, self.cnn_model, last_conv_layer)
                    
                    if heatmap is not None:
                        filename = os.path.basename(image_path)
                        cam_save_path = os.path.join(Config.RESULT_FOLDER, f"cam_{filename}")
                        save_and_display_gradcam(image_path, heatmap, cam_save_path)
                        heatmap_path = f"results/cam_{filename}" # Relative to static dir
            except Exception as e:
                logger.error(f"CNN Prediction error: {e}")
                cnn_score = self._mock_predict(image_path)
        else:
            cnn_score = self._mock_predict(image_path)
            
        # 2. Forensics Prediction
        forensic_score = self.forensics.get_forensic_score(image_path)
        
        # 3. Ensemble Logic (60% CNN, 40% Forensics)
        final_score = (cnn_score * 0.6) + (forensic_score * 0.4)
        
        # 4. Verdict and Risk Level
        verdict = "FAKE" if final_score >= 0.5 else "REAL"
        confidence = abs((final_score - 0.5) * 2) * 100 # Scale 0.5-1.0 to 0-100%
        
        if final_score < 0.3:
            risk_level = "Low"
        elif final_score < 0.7:
            risk_level = "Medium"
        else:
            risk_level = "High"
            
        return {
            "verdict": verdict,
            "confidence": round(confidence, 2),
            "risk_level": risk_level,
            "scores": {
                "cnn_score": round(cnn_score, 4),
                "forensic_score": round(forensic_score, 4),
                "combined_score": round(final_score, 4)
            },
            "heatmap_path": heatmap_path
        }
