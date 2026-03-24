import cv2
import os
import numpy as np
from uuid import uuid4
from utils.logger import logger
from config import Config

class VideoProcessor:
    def __init__(self, hybrid_detector):
        self.detector = hybrid_detector
        
    def extract_frames(self, video_path, frames_dir, fps=1):
        """Extracts frames from the video at a specified frame rate."""
        logger.info(f"Extracting frames from {video_path}")
        os.makedirs(frames_dir, exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(video_fps / fps) if video_fps > fps else 1
        
        count = 0
        extracted_count = 0
        frame_paths = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            if count % frame_interval == 0:
                frame_path = os.path.join(frames_dir, f"frame_{extracted_count:04d}.jpg")
                cv2.imwrite(frame_path, frame)
                frame_paths.append(frame_path)
                extracted_count += 1
                
            count += 1
            
            # Limit frames to prevent exhaustive processing and memory issues
            if extracted_count >= 30: # Max 30 frames per video
                break
                
        cap.release()
        return frame_paths

    def process_video(self, video_path):
        """
        Processes a video by extracting frames, running them through the ensemble,
        and aggregating the results.
        """
        try:
            # Create a unique directory for this video's frames
            video_id = str(uuid4())[:8]
            frames_dir = os.path.join(Config.UPLOAD_FOLDER, f"frames_{video_id}")
            
            frame_paths = self.extract_frames(video_path, frames_dir, fps=Config.FRAMES_PER_SECOND)
            
            if not frame_paths:
                return {"error": "Could not extract frames from video."}
                
            frame_results = []
            cnn_scores = []
            forensic_scores = []
            
            # Analyze each frame
            for i, frame_path in enumerate(frame_paths):
                # Generate heatmap for only a few frames to save processing time
                generate_heatmap = (i == 0 or i == len(frame_paths)//2)
                res = self.detector.predict_image(frame_path, generate_heatmap=generate_heatmap)
                frame_results.append(res)
                
                cnn_scores.append(res["scores"]["cnn_score"])
                forensic_scores.append(res["scores"]["forensic_score"])
                
            # Aggregate Results
            avg_cnn = np.mean(cnn_scores)
            avg_forensic = np.mean(forensic_scores)
            
            # For video, if one frame is highly suspiciously fake, the whole video is suspect
            max_cnn = np.max(cnn_scores)
            final_score = (max_cnn * 0.4) + (avg_cnn * 0.3) + (avg_forensic * 0.3)
            
            verdict = "FAKE" if final_score >= 0.5 else "REAL"
            confidence = abs((final_score - 0.5) * 2) * 100
            
            if final_score < 0.3:
                risk_level = "Low"
            elif final_score < 0.7:
                risk_level = "Medium"
            else:
                risk_level = "High"
                
            # Find a representative heatmap from the results
            rep_heatmap = next((res["heatmap_path"] for res in frame_results if res["heatmap_path"]), None)
            
            return {
                "verdict": verdict,
                "confidence": round(confidence, 2),
                "risk_level": risk_level,
                "scores": {
                    "avg_cnn_score": round(float(avg_cnn), 4),
                    "max_cnn_score": round(float(max_cnn), 4),
                    "avg_forensic_score": round(float(avg_forensic), 4),
                    "combined_score": round(float(final_score), 4)
                },
                "total_frames_analyzed": len(frame_paths),
                "heatmap_path": rep_heatmap
            }
            
        except Exception as e:
            logger.error(f"Video processing error: {e}")
            return {"error": str(e)}
