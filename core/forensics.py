import cv2
import numpy as np
import os
from PIL import Image, ImageChops, ImageEnhance

class ForensicsDetector:
    def __init__(self):
        # Initialize Haar Cascade for face detection
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

    def analyze_ela(self, image_path, quality=90):
        """Error Level Analysis. Returns an anomaly score (0: Real, 1: Fake)."""
        try:
            original = Image.open(image_path).convert('RGB')
            temp_filename = 'temp_ela.jpg'
            original.save(temp_filename, 'JPEG', quality=quality)
            compressed = Image.open(temp_filename)
            
            ela_image = ImageChops.difference(original, compressed)
            extrema = ela_image.getextrema()
            max_diff = max([ex[1] for ex in extrema])
            if max_diff == 0:
                max_diff = 1
            scale = 255.0 / max_diff
            ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)
            
            if os.path.exists(temp_filename):
                os.remove(temp_filename)
            
            # Calculate a normalized score based on bright pixels indicating artificial manipulation
            ela_array = np.array(ela_image)
            score = np.mean(ela_array) / 255.0
            return min(score * 2.5, 1.0) # Scale heuristic
        except Exception as e:
            print(f"ELA Error: {e}")
            return 0.5

    def analyze_fft(self, image_path):
        """Frequency Analysis using FFT. High frequency noise implies GAN/Deepfake mapping."""
        try:
            img = cv2.imread(image_path, 0)
            f = np.fft.fft2(img)
            fshift = np.fft.fftshift(f)
            # Add 1e-10 to prevent warning on log(0)
            magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-10)
            
            # High frequencies are at the edges of the shifted spectrum, tampering alters this
            high_freq_score = np.mean(magnitude_spectrum[magnitude_spectrum > np.median(magnitude_spectrum)])
            normalized_score = min(max((high_freq_score - 200) / 100, 0), 1)
            return normalized_score
        except Exception as e:
            print(f"FFT Error: {e}")
            return 0.5

    def analyze_prnu(self, image_path):
        """Simulated PRNU Noise Analysis. Estimates sensor pattern noise inconsistencies."""
        try:
            img = cv2.imread(image_path, 0)
            blurred = cv2.GaussianBlur(img, (5, 5), 0)
            noise = cv2.absdiff(img, blurred)
            score = np.var(noise) / 1000.0  # Normalized heuristic variance
            return min(score, 1.0)
        except Exception as e:
            print(f"PRNU Error: {e}")
            return 0.5
        
    def extract_faces(self, image_path):
        """Returns detected faces as bounding boxes."""
        try:
            img = cv2.imread(image_path)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            return faces
        except Exception as e:
            print(f"Face extraction error: {e}")
            return []

    def get_forensic_score(self, image_path):
        """Combine all forensic techniques into a single anomaly score."""
        ela_score = self.analyze_ela(image_path)
        fft_score = self.analyze_fft(image_path)
        prnu_score = self.analyze_prnu(image_path)
        
        # Weighted ensemble of forensic rules
        final_score = (ela_score * 0.4) + (fft_score * 0.4) + (prnu_score * 0.2)
        return float(final_score)
