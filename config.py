import os

class Config:
    # Base paths
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    
    # Upload & Result configurations
    UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
    RESULT_FOLDER = os.path.join(BASE_DIR, 'static', 'results')
    MAX_CONTENT_LENGTH = 100 * 1024 * 1024  # 100 MB max file size
    
    # Model configuration
    MODEL_DIR = os.path.join(BASE_DIR, 'models')
    MODEL_PATH = os.path.join(MODEL_DIR, 'deepfake_cnn.h5')
    
    # Input shapes
    IMG_HEIGHT = 224
    IMG_WIDTH = 224
    
    # Video inference settings
    FRAMES_PER_SECOND = 1  # How many frames per second to extract from video
    
    # Secret key
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'super-secret-deepfake-key-for-dev'

    @staticmethod
    def init_app(app):
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(Config.RESULT_FOLDER, exist_ok=True)
        os.makedirs(Config.MODEL_DIR, exist_ok=True)
        pass

class DevelopmentConfig(Config):
    DEBUG = True

class ProductionConfig(Config):
    DEBUG = False

config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'default': DevelopmentConfig
}
