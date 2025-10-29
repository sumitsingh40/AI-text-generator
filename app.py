import streamlit as st
import time
from sentiment_text_generator import generate_sentiment_text

# Set page configuration
st.set_page_config(
    page_title="AI Sentiment Text Generator",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #424242;
        margin-bottom: 1rem;
    }
    .sentiment-positive {
        color: #4CAF50;
        font-weight: bold;
    }
    .sentiment-negative {
        color: #F44336;
        font-weight: bold;
    }
    .sentiment-neutral {
        color: #9E9E9E;
        font-weight: bold;
    }
    .stTextInput>div>div>input {
        font-size: 1.1rem;
    }
    .output-text {
        background-color: #f5f5f5;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1E88E5;
        font-size: 1.1rem;
        line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)

# App header
st.markdown("<h1 class='main-header'>AI Sentiment Text Generator</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Generate text based on sentiment analysis or your chosen sentiment</p>", unsafe_allow_html=True)

# Sidebar for settings
with st.sidebar:
    st.header("Settings")
    
    # Option to manually select sentiment
    manual_sentiment_option = st.checkbox("Manually select sentiment", value=False)
    
    if manual_sentiment_option:
        manual_sentiment = st.radio(
            "Choose sentiment:",
            options=["positive", "negative", "neutral"],
            index=0
        )
    else:
        manual_sentiment = None
    
    # Text length slider
    max_length = st.slider(
        "Maximum text length (characters):",
        min_value=100,
        max_value=500,
        value=200,
        step=50
    )
    
    # About section
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    This application uses:
    - Sentiment analysis to detect the emotion in your prompt
    - GPT-2 for generating text that matches the sentiment
    - Streamlit for the user interface
    
    Enter a prompt and the AI will generate text that matches
    the detected sentiment or your manually selected sentiment.
    """)

# Main content area
st.markdown("### Enter your prompt")
user_prompt = st.text_area(
    "Type a prompt for the AI to analyze and generate text from:",
    height=100,
    placeholder="Example: The future of artificial intelligence..."
)

# Generate button
if st.button("Generate Text", type="primary"):
    if not user_prompt:
        st.error("Please enter a prompt first!")
    else:
        with st.spinner("Analyzing sentiment and generating text..."):
            # Add a small delay to show the spinner (for better UX)
            time.sleep(0.5)
            
            # Generate text based on sentiment
            result = generate_sentiment_text(
                user_prompt,
                manual_sentiment=manual_sentiment,
                max_length=max_length
            )
            
            # Display detected sentiment with appropriate styling
            sentiment = result['detected_sentiment']
            sentiment_class = f"sentiment-{sentiment}"
            
            st.markdown("### Results")
            st.markdown(f"**Detected Sentiment:** <span class='{sentiment_class}'>{sentiment.capitalize()}</span>", unsafe_allow_html=True)
            
            # Display generated text
            st.markdown("### Generated Text")
            st.markdown(f"<div class='output-text'>{result['generated_text']}</div>", unsafe_allow_html=True)
            
            # Option to copy text
            st.markdown("---")
            st.text_area("Copy generated text:", value=result['generated_text'], height=150)

# Footer
st.markdown("---")
st.markdown("Built with Streamlit, Transformers, and NLTK")