import streamlit as st
import torch
from PIL import Image
from transformers import ViTImageProcessor, ViTForImageClassification
from recommendation_engine import RecommendationEngine

# --- CONFIGURATION (for the Vision Transformer) ---
MODEL_PATH = 'models/disease_classifier_vit.pth'
MODEL_NAME = 'google/vit-base-patch16-224-in21k' # The same ViT you trained
RECOMMENDATIONS_PATH = 'data/recommendations.csv'
# This list MUST EXACTLY MATCH the alphabetical order from the training output
CLASS_NAMES = ['Tomato___Bacterial_spot', 'Tomato___healthy', 'Tomato___Late_blight']
CLASS_TO_KEY = {
    'Tomato___Bacterial_spot': 'bacterial_spot',
    'Tomato___healthy': 'healthy',
    'Tomato___Late_blight': 'late_blight'
}

# --- NEW: Load the ViT Model and Processor ---
@st.cache_resource
def load_model_and_processor():
    device = torch.device("cpu")
    processor = ViTImageProcessor.from_pretrained(MODEL_NAME)
    model = ViTForImageClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(CLASS_NAMES)
    )
    # Load your fine-tuned weights
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model, processor

model, processor = load_model_and_processor()

# --- Load the Recommendation Engine (same as before) ---
@st.cache_resource
def load_engine():
    return RecommendationEngine(RECOMMENDATIONS_PATH)

engine = load_engine()

# --- NEW: Image Transformation using the ViT Processor ---
def transform_image(image):
    # The ViT processor handles everything: resizing, normalization, etc.
    return processor(images=image, return_tensors="pt")['pixel_values']

# --- The Streamlit User Interface (almost identical to before) ---
st.set_page_config(layout="wide", page_title="AgriVision AI (ViT Edition)")
st.title("AgriVision AI 🌿 (Vision Transformer Edition)")
st.write("Upload a leaf image to diagnose its health using a state-of-the-art Vision Transformer.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption='Uploaded Image.', use_column_width=True)
    st.write("")
    
    with st.spinner('Analyzing with Vision Transformer...'):
        image_tensor = transform_image(image)
        with torch.no_grad():
            outputs = model(image_tensor)
            logits = outputs.logits
            predicted_idx = torch.argmax(logits, 1).item()
            
            prediction_class = CLASS_NAMES[predicted_idx]
            prediction_key = CLASS_TO_KEY[prediction_class]

    recommendation = engine.get_recommendation(prediction_key)
    
    # ... The rest of your UI code for displaying the results is exactly the same ...
    st.subheader("Diagnosis Result")
    if recommendation:
        if prediction_key == 'healthy':
            st.success(f"**Status:** {recommendation.get('disease_name', 'Unknown')}")
        else:
            st.error(f"**Status:** {recommendation.get('disease_name', 'Unknown')}")
        
        st.write(f"**Description:** {recommendation.get('description', 'No description available.')}")
        st.subheader("Recommendations")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Organic Treatment")
            st.info(recommendation.get('organic_treatment', 'N/A'))
        with col2:
            st.markdown("#### Chemical Treatment")
            st.warning(recommendation.get('chemical_treatment', 'N/A'))
        st.subheader("Prevention Plan")
        st.markdown(f"> {recommendation.get('prevention', 'No prevention tips available.')}")
    else:
        st.error("Could not retrieve recommendations.")