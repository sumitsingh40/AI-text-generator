import torch
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Download necessary NLTK data
try:
    nltk.data.find('vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')

class SentimentAnalyzer:
    def __init__(self):
        # Initialize VADER sentiment analyzer
        self.vader = SentimentIntensityAnalyzer()
        
        # Initialize Hugging Face transformer model for more advanced sentiment analysis
        self.model_name = "distilbert-base-uncased-finetuned-sst-2-english"
        self.sentiment_classifier = pipeline("sentiment-analysis", model=self.model_name)
    
    def analyze_sentiment(self, text):
        """
        Analyze the sentiment of the input text using both VADER and transformer models
        Returns: 'positive', 'negative', or 'neutral'
        """
        # Get VADER sentiment scores
        vader_scores = self.vader.polarity_scores(text)
        
        # Get transformer model sentiment
        transformer_result = self.sentiment_classifier(text)[0]
        
        # Combine both models for better accuracy
        compound_score = vader_scores['compound']
        transformer_label = transformer_result['label']
        transformer_score = transformer_result['score']
        
        # Determine final sentiment
        if compound_score >= 0.05 and transformer_label == 'POSITIVE':
            return 'positive'
        elif compound_score <= -0.05 and transformer_label == 'NEGATIVE':
            return 'negative'
        else:
            # If models disagree or scores are in the neutral range
            if abs(compound_score) < 0.05:
                return 'neutral'
            elif transformer_score > 0.8:  # High confidence from transformer
                return 'positive' if transformer_label == 'POSITIVE' else 'negative'
            else:
                return 'positive' if compound_score > 0 else 'negative'

class TextGenerator:
    def __init__(self):
        # Initialize GPT-2 model for text generation
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.model = GPT2LMHeadModel.from_pretrained("gpt2")
        
        # Sentiment-specific prompts to guide generation
        self.sentiment_prompts = {
            'positive': [
                "I had a wonderful experience that filled me with joy.",
                "The future looks bright and full of opportunities.",
                "It was an amazing achievement that exceeded all expectations."
            ],
            'negative': [
                "Unfortunately, the situation has deteriorated significantly.",
                "The disappointing outcome left much to be desired.",
                "The problems continued to mount, creating a challenging environment."
            ],
            'neutral': [
                "The report contains several key findings worth noting.",
                "The analysis presents both advantages and disadvantages to consider.",
                "The data suggests several possible interpretations of the results."
            ]
        }
    
    def generate_text(self, prompt, sentiment, max_length=200):
        """
        Generate text based on the input prompt and desired sentiment
        """
        # Select a sentiment-specific starter if the prompt is very short
        if len(prompt.split()) < 3:
            sentiment_starter = self.sentiment_prompts[sentiment][torch.randint(0, len(self.sentiment_prompts[sentiment]), (1,)).item()]
            full_prompt = f"{sentiment_starter} {prompt}"
        else:
            full_prompt = prompt
            
        # Encode the prompt
        inputs = self.tokenizer.encode(full_prompt, return_tensors="pt")
        
        # Generate text
        outputs = self.model.generate(
            inputs,
            max_length=max_length,
            num_return_sequences=1,
            temperature=0.9,  # Higher temperature for more creative outputs
            top_k=50,
            top_p=0.95,
            repetition_penalty=1.2,  # Discourage repetition
            do_sample=True,
            pad_token_id=self.tokenizer.eos_token_id
        )
        
        # Decode the generated text
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        return generated_text

# Main function to analyze sentiment and generate text
def generate_sentiment_text(input_prompt, manual_sentiment=None, max_length=200):
    """
    Main function that combines sentiment analysis and text generation
    
    Args:
        input_prompt: User input text
        manual_sentiment: Optional override for sentiment ('positive', 'negative', 'neutral')
        max_length: Maximum length of generated text
        
    Returns:
        Dictionary with detected sentiment and generated text
    """
    sentiment_analyzer = SentimentAnalyzer()
    text_generator = TextGenerator()
    
    # Determine sentiment (either from analysis or manual override)
    if manual_sentiment and manual_sentiment in ['positive', 'negative', 'neutral']:
        sentiment = manual_sentiment
    else:
        sentiment = sentiment_analyzer.analyze_sentiment(input_prompt)
    
    # Generate text based on the sentiment
    generated_text = text_generator.generate_text(input_prompt, sentiment, max_length)
    
    return {
        'detected_sentiment': sentiment,
        'generated_text': generated_text
    }