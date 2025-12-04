# app.py - Memory Optimized Version

import streamlit as st
from transformers import pipeline
import gc
import torch

# MEMORY OPTIMIZATION: Use smaller, lighter models
@st.cache_resource
def load_sentiment_model():
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

@st.cache_resource
def load_ner_model():
    return pipeline("ner", model="dslim/bert-base-NER", grouped_entities=True)

@st.cache_resource
def load_generation_model():
    # Using smaller GPT-2 instead of gpt2-medium
    return pipeline("text-generation", model="gpt2")

@st.cache_resource
def load_summarization_model():
    # Using distilbart (smaller)
    return pipeline("summarization", model="sshleifer/distilbart-cnn-6-6")

@st.cache_resource
def load_translation_model():
    return pipeline("translation_en_to_fr", model="Helsinki-NLP/opus-mt-en-fr")

@st.cache_resource
def load_qa_model():
    return pipeline("question-answering", model="distilbert-base-cased-distilled-squad")

@st.cache_resource
def load_grammar_model():
    return pipeline("text2text-generation", model="prithivida/grammar_error_correcter_v1")

@st.cache_resource
def load_vqa_model():
    return pipeline("visual-question-answering", model="dandelin/vilt-b32-finetuned-vqa")

# Optional: Set page layout
st.set_page_config(page_title="NLP App", page_icon="🧠", layout="centered")

# App Title
st.title("🧠 Text Analysis & Generation App")
st.caption("⚡ Memory-optimized with smaller models for faster performance")

# Task selection in sidebar
task = st.sidebar.selectbox(
    "Choose NLP Task",
    (
        "Sentiment Analysis",
        "Named Entity Recognition (NER)",
        "Text Generation",
        "Summarization",
        "Translation (English to French)",
        "Question Answering",
        "Grammar & Spelling Correction",
        "Visual Question Answering (VQA)"
    )
)

# Common input only for relevant tasks
if task not in ["Question Answering", "Grammar & Spelling Correction", "Visual Question Answering (VQA)"]:
    user_input = st.text_area("Enter your text here:", height=150)

# Step-by-step explanation toggle
show_steps = st.checkbox("Show Step-by-Step Explanation")

# Define pipeline and run
if task == "Sentiment Analysis":
    if st.button("Analyze Sentiment", type="primary"):
        if not user_input:
            st.warning("⚠️ Please enter some text first!")
        else:
            with st.spinner("🔄 Analyzing sentiment..."):
                try:
                    nlp = load_sentiment_model()
                    result = nlp(user_input)
                    
                    # Display result with better formatting
                    st.success("✅ Analysis Complete!")
                    sentiment = result[0]['label']
                    score = result[0]['score']
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Sentiment", sentiment)
                    with col2:
                        st.metric("Confidence", f"{score:.2%}")

                    if show_steps:
                        st.markdown("""
                        ### 🧠 How it works:
                        1. Text is tokenized into tokens
                        2. Tokens are passed into DistilBERT (optimized transformer model)
                        3. Model returns sentiment label (POSITIVE/NEGATIVE) with confidence score
                        """)
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

elif task == "Named Entity Recognition (NER)":
    if st.button("Extract Entities", type="primary"):
        if not user_input:
            st.warning("⚠️ Please enter some text first!")
        else:
            with st.spinner("🔄 Extracting entities..."):
                try:
                    nlp = load_ner_model()
                    result = nlp(user_input)
                    
                    if result:
                        st.success(f"✅ Found {len(result)} entities!")
                        
                        # Group by entity type
                        entity_types = {}
                        for entity in result:
                            ent_type = entity['entity_group']
                            if ent_type not in entity_types:
                                entity_types[ent_type] = []
                            entity_types[ent_type].append(entity['word'])
                        
                        for ent_type, words in entity_types.items():
                            st.write(f"**{ent_type}:** {', '.join(words)}")
                    else:
                        st.info("No entities found in the text.")

                    if show_steps:
                        st.markdown("""
                        ### 🧠 How it works:
                        1. Text is tokenized into words and subwords
                        2. Each token is classified (PERSON, LOCATION, ORGANIZATION, etc.)
                        3. Tokens with the same entity are grouped into full names or phrases
                        """)
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

elif task == "Text Generation":
    max_len = st.slider("Max Output Length", min_value=20, max_value=150, value=50)
    if st.button("Generate Text", type="primary"):
        if not user_input:
            st.warning("⚠️ Please enter a prompt first!")
        else:
            with st.spinner("🔄 Generating text... (using smaller GPT-2 model)"):
                try:
                    nlp = load_generation_model()
                    result = nlp(user_input, max_length=max_len, do_sample=True, temperature=0.9)
                    
                    st.success("✅ Generation Complete!")
                    st.write("### ✍️ Generated Text:")
                    st.info(result[0]["generated_text"])

                    if show_steps:
                        st.markdown("""
                        ### 🧠 How it works:
                        1. Your text prompt is tokenized
                        2. GPT-2 model generates the next most likely words (autocompletion)
                        3. Tokens are decoded back to human-readable text
                        
                        *Note: Using GPT-2 base model (smaller, faster)*
                        """)
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

elif task == "Summarization":
    if st.button("Summarize Text", type="primary"):
        if not user_input:
            st.warning("⚠️ Please enter text to summarize!")
        elif len(user_input.split()) < 50:
            st.warning("⚠️ Text is too short to summarize. Please enter at least 50 words.")
        else:
            with st.spinner("🔄 Summarizing text..."):
                try:
                    nlp = load_summarization_model()
                    result = nlp(user_input, max_length=100, min_length=30, do_sample=False)
                    
                    st.success("✅ Summary Generated!")
                    st.write("### 📄 Summary:")
                    st.info(result[0]["summary_text"])

                    if show_steps:
                        st.markdown("""
                        ### 🧠 How it works:
                        1. Input text is encoded using a transformer encoder
                        2. DistilBART decoder generates a shorter version
                        3. Output is cleaned and presented as a summary
                        
                        *Note: Using DistilBART (optimized, faster)*
                        """)
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

elif task == "Translation (English to French)":
    if st.button("Translate", type="primary"):
        if not user_input:
            st.warning("⚠️ Please enter text to translate!")
        else:
            with st.spinner("🔄 Translating to French..."):
                try:
                    nlp = load_translation_model()
                    result = nlp(user_input)
                    
                    st.success("✅ Translation Complete!")
                    st.write("### 🇫🇷 Translated Text:")
                    st.info(result[0]["translation_text"])

                    if show_steps:
                        st.markdown("""
                        ### 🧠 How it works:
                        1. English text is tokenized and passed through an encoder
                        2. A French decoder generates equivalent French phrases
                        3. Tokens are decoded into the final translated text
                        
                        *Note: Using Helsinki-NLP's OPUS-MT model*
                        """)
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

elif task == "Question Answering":
    st.write("### ❓ Question Answering")
    question = st.text_input("Enter your question:")
    context = st.text_area("Enter the context paragraph:", height=150)
    
    if st.button("Get Answer", type="primary"):
        if not question or not context:
            st.warning("⚠️ Please enter both a question and a context.")
        else:
            with st.spinner("🔄 Finding answer..."):
                try:
                    nlp = load_qa_model()
                    result = nlp(question=question, context=context)
                    
                    st.success("✅ Answer Found!")
                    st.write("### 💡 Answer:")
                    st.info(result['answer'])
                    st.write(f"**Confidence:** {result['score']:.2%}")

                    if show_steps:
                        st.markdown("""
                        ### 🧠 How it works:
                        1. The question and context are combined and tokenized
                        2. The model identifies the span of text in the context that answers the question
                        3. Returns the answer with its position and confidence score
                        """)
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

elif task == "Grammar & Spelling Correction":
    st.write("### 📝 Grammar & Spelling Corrector")
    text = st.text_area("Enter a sentence or paragraph with grammatical errors:", height=150)

    if st.button("Correct Grammar", type="primary"):
        if not text:
            st.warning("⚠️ Please enter some text.")
        else:
            with st.spinner("🔄 Correcting grammar..."):
                try:
                    corrector = load_grammar_model()
                    result = corrector(text)
                    
                    st.success("✅ Corrected!")
                    st.write("### ✏️ Original Text:")
                    st.text(text)
                    st.write("### ✅ Corrected Text:")
                    st.info(result[0]['generated_text'])

                    if show_steps:
                        st.markdown("""
                        ### 🧠 How it works:
                        1. Your input is treated as a "text-to-text" problem
                        2. It is passed to a T5 model fine-tuned on grammatically incorrect vs. correct pairs
                        3. The model outputs the corrected version of your input
                        """)
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

elif task == "Visual Question Answering (VQA)":
    st.write("### 🖼️ Upload an image and ask a question about it.")

    uploaded_image = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    question = st.text_input("Ask a question about the image:")

    if uploaded_image and question:
        from PIL import Image
        image = Image.open(uploaded_image)

        st.image(image, caption="Uploaded Image", use_container_width=True)

        if st.button("Get Answer", type="primary"):
            with st.spinner("🔄 Analyzing image and question..."):
                try:
                    vqa_pipeline = load_vqa_model()
                    result = vqa_pipeline(image=image, question=question)
                    
                    st.success("✅ Answer Found!")
                    st.write("### 💡 Answer:")
                    st.info(result[0]['answer'])
                    st.write(f"**Confidence:** {result[0]['score']:.2%}")

                    if show_steps:
                        st.markdown("""
                        ### 🧠 How it works:
                        1. The image is converted into visual embeddings using a Vision Transformer (ViT)
                        2. The question is encoded as text
                        3. Both are processed together by a VQA model (ViLT) to generate an answer
                        """)
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
    else:
        st.info("📌 Please upload an image and type a question.")

# Footer
st.markdown("---")
st.caption("💡 Tip: First-time model loading takes 30-60 seconds. Subsequent uses are instant!")

