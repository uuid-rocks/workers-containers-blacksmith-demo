import io
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, Field
from src.model import Forest

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pydantic models for request/response validation


class ClassificationResponse(BaseModel):
    """Response model for image classification"""

    extracted_text: str = Field(..., description='The extracted and classified text from the image')
    confidence: float = Field(..., description='Average confidence score for the classification')
    num_characters: int = Field(..., description='Number of characters detected')
    processing_time_ms: float = Field(..., description='Processing time in milliseconds')
    timestamp: str = Field(
        ..., description='ISO timestamp of when the classification was performed'
    )


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    version: str = '1.0.0'
    model_loaded: bool = Field(..., description='Whether the ML model is loaded and ready')


class ErrorResponse(BaseModel):
    error: str
    detail: str
    timestamp: str


# Global variable to store the ML model (will be loaded on container startup)
model = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Manage application lifespan events"""
    # Startup
    global model
    try:
        model_path = '/app/model/decision_forest.pkl'
        if not os.path.exists(model_path):
            # Fallback for local development
            model_path = 'model/decision_forest.pkl'

        model = Forest.load(model_path)
        logger.info('✅ Random Forest model loaded successfully')
    except Exception as e:
        logger.error(f'❌ Error loading model: {e}')
        # Don't fail startup, but model will be None

    yield

    # Shutdown (cleanup if needed)
    logger.info('🔄 Application shutting down')


# Create FastAPI app instance
app = FastAPI(
    title='Shop Titans Text Classification API',
    description='API for extracting and classifying digits/text from images using Random Forest ML model',
    version='1.0.0',
    docs_url='/docs',
    redoc_url='/redoc',
    lifespan=lifespan,
)


@app.get('/')
async def root():
    """Welcome endpoint"""
    return {
        'message': 'Welcome to Shop Titans Text Classification API!',
        'description': 'Upload images to extract and classify digits/text',
        'endpoints': {
            'classify': 'POST /classify - Upload image for text classification',
            'health': 'GET /health - Health check',
            'docs': 'GET /docs - API documentation',
        },
        'timestamp': datetime.now(timezone.utc).isoformat(),
    }


@app.get('/health', response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    global model
    return HealthResponse(
        status='healthy',
        model_loaded=model is not None,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.post('/classify', response_model=ClassificationResponse)
async def classify_image(file: UploadFile = File(...)):
    """
    Classify text/digits in an uploaded image.

    Accepts image files (PNG, JPG, JPEG) and returns extracted text.
    """
    start_time = time.time()

    try:
        # Validate file type
        if not file.content_type or not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail='File must be an image (PNG, JPG, JPEG)')

        # Read and process the image
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))

        # Extract text using the classification logic
        extracted_text, confidence, num_chars = await classify_text_in_image(image)

        processing_time = (time.time() - start_time) * 1000  # Convert to milliseconds

        return ClassificationResponse(
            extracted_text=extracted_text,
            confidence=confidence,
            num_characters=num_chars,
            processing_time_ms=processing_time,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    except Exception as e:
        processing_time = (time.time() - start_time) * 1000
        logger.error(f'Error processing image: {str(e)}')
        raise HTTPException(status_code=500, detail=f'Error processing image: {str(e)}')


async def classify_text_in_image(image: Image.Image) -> tuple[str, float, int]:
    """
    Extract and classify text from an image using the Forest model.

    This implementation uses the new Forest class which matches the reference implementation.

    Args:
        image: PIL Image to process

    Returns:
        Tuple of (extracted_text, confidence, num_characters)
    """
    global model

    # Check if model is loaded
    if model is None:
        logger.error('Model not loaded')
        return 'ERROR', 0.0, 0

    try:
        # Use the Forest model's predict method which handles the entire pipeline
        prediction = model.predict(image)

        # Remove commas as in the reference eval_forest.py
        prediction = prediction.replace(',', '')

        # For now, return basic metrics since the Forest class doesn't expose confidence per character
        # This matches the simplified approach in the reference eval_forest.py
        num_characters = len(prediction) if prediction else 0
        confidence = 1.0 if prediction else 0.0  # Simplified confidence

        return prediction, confidence, num_characters

    except Exception as e:
        logger.error(f'Error in classify_text_in_image: {str(e)}')
        return 'ERROR', 0.0, 0


if __name__ == '__main__':
    import uvicorn

    port = int(os.environ.get('PORT', 4000))
    uvicorn.run(app, host='0.0.0.0', port=port)
