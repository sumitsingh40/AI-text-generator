import streamlit as st
from sentiment_text_generator import (
    SUPPORTED_SENTIMENTS,
    GenerationConfig,
    generate_text,
    detect_sentiment,
)

st.set_page_config(page_title="Sentiment-Driven Text Generator", page_icon="✨", layout="centered")

st.title("✨ Sentiment-Driven Text Generator")

with st.sidebar:
    st.header("Controls")
    manual_sentiment = st.selectbox(
        "Sentiment (optional)",
        options=["Auto (detect)", *SUPPORTED_SENTIMENTS],
        index=0,
    )
    desired_words = st.slider("Desired length (words)", min_value=40, max_value=400, value=120, step=10)
    num_candidates = st.slider("Diversity (candidates)", min_value=1, max_value=8, value=4)
    temperature = st.slider("Creativity (temperature)", min_value=0.1, max_value=1.5, value=0.9, step=0.1)
    top_p = st.slider("Top-p (nucleus)", min_value=0.1, max_value=1.0, value=0.95, step=0.05)
    seed = st.number_input("Random seed (optional)", min_value=0, step=1, value=0)
    use_seed = st.checkbox("Use seed", value=False)

st.write("Enter a topic or prompt. The app will detect sentiment or use your choice, then craft a coherent paragraph aligned with that sentiment.")

prompt = st.text_area("Your prompt", height=140, placeholder="e.g., Reflect on the future of renewable energy.")

if st.button("Generate", type="primary"):
    if not prompt.strip():
        st.warning("Please enter a prompt.")
    else:
        with st.spinner("Generating..."):
            sentiment_arg = None if manual_sentiment == "Auto (detect)" else manual_sentiment
            cfg = GenerationConfig(
                desired_word_count=int(desired_words),
                num_candidates=int(num_candidates),
                temperature=float(temperature),
                top_p=float(top_p),
                seed=int(seed) if use_seed else None,
            )
            output = generate_text(prompt, sentiment_arg, cfg)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Prompt Sentiment")
            st.write(f"Detected: {output.prompt_sentiment.label} ({output.prompt_sentiment.confidence:.2f})")
        with col2:
            st.subheader("Target Sentiment")
            st.write(output.used_sentiment)

        st.subheader("Generated Text")
        st.write(output.text)

        with st.expander("Why this result? (candidates)"):
            for idx, (cand, score) in enumerate(output.candidates, start=1):
                st.markdown(f"**Candidate {idx}** — score: {score:.3f}")
                st.write(cand)
                st.markdown("---")

st.markdown("---")
with st.expander("How it works"):
    st.markdown(
        """
        - The prompt's sentiment is detected using a pre-trained classifier.
        - A small language model (default GPT-2) generates a few candidates conditioned on your topic and desired sentiment.
        - The candidates are re-scored by the classifier for alignment to the target sentiment, and the best one is selected.
        - You can override the sentiment manually and tune sampling parameters.
        """
    )
