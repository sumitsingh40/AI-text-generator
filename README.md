# AI Sentiment Text Generator

This application generates text based on the sentiment of the input prompt. It uses natural language processing to analyze the sentiment of the user's input and then generates text that aligns with that sentiment (positive, negative, or neutral).

## Features

- **Sentiment Analysis**: Automatically detects the sentiment of input prompts
- **Text Generation**: Produces coherent paragraphs matching the detected sentiment
- **Interactive UI**: User-friendly Streamlit interface
- **Customization Options**:
  - Manual sentiment selection
  - Adjustable text length
  - Copy-to-clipboard functionality

## Technical Approach

### Sentiment Analysis

The application uses a dual-model approach for sentiment analysis:
1. **VADER** (Valence Aware Dictionary and sEntiment Reasoner) - A lexicon and rule-based sentiment analysis tool specifically attuned to sentiments expressed in social media
2. **DistilBERT** - A transformer-based model fine-tuned for sentiment classification

By combining these two approaches, the system achieves more robust sentiment detection across various types of input text.

### Text Generation

For text generation, the application uses:
- **GPT-2** - A transformer-based language model that can generate coherent and contextually relevant text
- **Sentiment-specific prompting** - Custom prompt engineering to guide the model toward generating text with the appropriate sentiment

### Frontend Interface

The user interface is built with Streamlit, providing:
- Clean, responsive design
- Intuitive controls
- Real-time feedback
- Styled output based on sentiment

## Setup Instructions

### Prerequisites

- Python 3.7 or higher
- pip (Python package installer)

### Installation

1. Clone this repository or download the source code
2. Navigate to the project directory
3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Running the Application

Run the Streamlit app with:

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`.

## Usage

1. Enter a prompt in the text area
2. (Optional) Adjust settings in the sidebar:
   - Toggle manual sentiment selection
   - Adjust maximum text length
3. Click "Generate Text"
4. View the detected sentiment and generated text
5. Copy the generated text if desired

## Project Challenges

During the development of this project, several challenges were addressed:

1. **Sentiment Analysis Accuracy**: Combining multiple models improved accuracy across different types of input text
2. **Text Generation Control**: Guiding the language model to generate text with specific sentiment characteristics required careful prompt engineering
3. **Model Size vs. Performance**: Balancing model size with generation quality and speed for a responsive user experience
4. **UI/UX Design**: Creating an intuitive interface that clearly communicates the sentiment analysis results

## Future Enhancements

Potential improvements for future versions:
- Fine-tuning the text generation model specifically for sentiment-based generation
- Adding more sentiment categories (beyond positive/negative/neutral)
- Implementing additional text customization options (style, tone, etc.)
- Adding export options for generated text (PDF, Word, etc.)

## License

This project is open source and available under the MIT License.

## Acknowledgments

- Hugging Face for providing pre-trained transformer models
- NLTK team for the VADER sentiment analysis tool
- Streamlit for the frontend framework