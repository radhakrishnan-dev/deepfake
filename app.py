from flask import Flask, request, jsonify, render_template, send_from_directory
import os
from werkzeug.utils import secure_filename
from config import config
from utils.logger import logger
from core.ensemble import HybridDetector
from core.video_processor import VideoProcessor

app = Flask(__name__)

# Load config based on environment
env = os.environ.get('FLASK_ENV', 'default')
app.config.from_object(config[env])
config[env].init_app(app)

# Initialize Detector and Processor
logger.info("Initializing Hybrid Deepfake Detector...")
detector = HybridDetector()
video_processor = VideoProcessor(detector)

ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg'}
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov'}

def allowed_file(filename, allowed_set):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_set

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict/image', methods=['POST'])
def predict_image():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
        
    if file and allowed_file(file.filename, ALLOWED_IMAGE_EXTENSIONS):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            result = detector.predict_image(filepath)
            # Format heatmap path for client mapping
            if result.get("heatmap_path"):
                result["heatmap_url"] = f"/{result['heatmap_path']}"
            else:
                result["heatmap_url"] = None
                
            return jsonify(result)
        except Exception as e:
            logger.error(f"Error predicting image: {e}")
            return jsonify({"error": str(e)}), 500
            
    return jsonify({"error": "Invalid file type. Only JPG, PNG allowed."}), 400

@app.route('/predict/video', methods=['POST'])
def predict_video():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
        
    if file and allowed_file(file.filename, ALLOWED_VIDEO_EXTENSIONS):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            result = video_processor.process_video(filepath)
            if result.get("heatmap_path"):
                result["heatmap_url"] = f"/{result['heatmap_path']}"
            else:
                result["heatmap_url"] = None
                
            return jsonify(result)
        except Exception as e:
            logger.error(f"Error predicting video: {e}")
            return jsonify({"error": str(e)}), 500

    return jsonify({"error": "Invalid video file type. Only MP4, AVI, MOV allowed."}), 400

@app.route('/results/<path:filename>')
def serve_results(filename):
    """Serves the generated Grad-CAM heatmaps."""
    return send_from_directory(app.config['RESULT_FOLDER'], filename)

if __name__ == '__main__':
    logger.info("Starting Flask Server...")
    # Run the application
    app.run(host='0.0.0.0', port=5000, debug=app.config['DEBUG'])
