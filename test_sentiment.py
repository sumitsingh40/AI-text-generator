from sentiment_text_generator import SentimentAnalyzer

def test_sentiment_analyzer():
    """Test the sentiment analyzer with various inputs"""
    analyzer = SentimentAnalyzer()
    
    # Test positive sentences
    positive_texts = [
        "I love this product, it's amazing!",
        "The experience was wonderful and exceeded my expectations.",
        "I'm very happy with the results."
    ]
    
    # Test negative sentences
    negative_texts = [
        "This is terrible and disappointing.",
        "I hate how this turned out.",
        "The service was awful and I won't be returning."
    ]
    
    # Test neutral sentences
    neutral_texts = [
        "The product arrived yesterday.",
        "It contains several features worth noting.",
        "The report presents both advantages and disadvantages."
    ]
    
    print("Testing Positive Texts:")
    for text in positive_texts:
        sentiment = analyzer.analyze_sentiment(text)
        print(f"Text: '{text}'\nDetected Sentiment: {sentiment}\n")
    
    print("Testing Negative Texts:")
    for text in negative_texts:
        sentiment = analyzer.analyze_sentiment(text)
        print(f"Text: '{text}'\nDetected Sentiment: {sentiment}\n")
    
    print("Testing Neutral Texts:")
    for text in neutral_texts:
        sentiment = analyzer.analyze_sentiment(text)
        print(f"Text: '{text}'\nDetected Sentiment: {sentiment}\n")

if __name__ == "__main__":
    test_sentiment_analyzer()