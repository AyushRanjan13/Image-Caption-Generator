import streamlit as st
import numpy as np
import pickle
from io import BytesIO
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

print("=== CapGen NEW main.py loaded ===")

# ==========================
# Global config
# ==========================
st.set_page_config(
    page_title="CapGen",
    layout="wide",
)

# IMPORTANT: must match training
MAX_LENGTH = 34  # change if your Kaggle notebook printed a different value


# ==========================
# Custom Layers (same as training)
# ==========================

@tf.keras.utils.register_keras_serializable()
class PositionalEmbedding(layers.Layer):
    def __init__(self, max_len: int, vocab_size: int, d_model: int, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.token_emb = layers.Embedding(input_dim=vocab_size, output_dim=d_model)
        self.pos_emb = layers.Embedding(input_dim=max_len, output_dim=d_model)

    def call(self, inputs):
        seq_len = tf.shape(inputs)[1]
        positions = tf.range(start=0, limit=seq_len, delta=1)
        pos_embeddings = self.pos_emb(positions)          # (seq_len, d_model)
        pos_embeddings = pos_embeddings[tf.newaxis, :, :] # (1, seq_len, d_model)
        token_embeddings = self.token_emb(inputs)         # (batch, seq_len, d_model)
        return token_embeddings + pos_embeddings

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "max_len": self.max_len,
                "vocab_size": self.vocab_size,
                "d_model": self.d_model,
            }
        )
        return config


@tf.keras.utils.register_keras_serializable()
class TransformerDecoderLayer(layers.Layer):
    def __init__(self, d_model: int, num_heads: int, ff_dim: int, rate: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate

        head_dim = d_model // num_heads

        self.self_attn = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=head_dim,
            dropout=0.0,
        )
        self.cross_attn = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=head_dim,
            dropout=0.0,
        )

        self.ffn_dense1 = layers.Dense(ff_dim, activation="relu")
        self.ffn_dense2 = layers.Dense(d_model)

        self.norm1 = layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = layers.LayerNormalization(epsilon=1e-6)
        self.norm3 = layers.LayerNormalization(epsilon=1e-6)

        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)
        self.dropout3 = layers.Dropout(rate)

    def call(self, x, enc_output, training=None):
        # self-attention
        attn1 = self.self_attn(query=x, value=x, key=x, use_causal_mask=True)
        attn1 = self.dropout1(attn1, training=training)
        out1 = self.norm1(x + attn1)

        # cross-attention
        attn2 = self.cross_attn(query=out1, value=enc_output, key=enc_output)
        attn2 = self.dropout2(attn2, training=training)
        out2 = self.norm2(out1 + attn2)

        # feed-forward
        ffn_out = self.ffn_dense1(out2)
        ffn_out = self.ffn_dense2(ffn_out)
        ffn_out = self.dropout3(ffn_out, training=training)
        out3 = self.norm3(out2 + ffn_out)

        return out3

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "d_model": self.d_model,
                "num_heads": self.num_heads,
                "ff_dim": self.ff_dim,
                "rate": self.rate,
            }
        )
        return config


# ==========================
# Loaders
# ==========================

@st.cache_resource(show_spinner=False)
def load_caption_model(model_path: str):
    # NOTE: no safe_mode here, to be compatible with your local Keras
    return load_model(
        model_path,
        custom_objects={
            "PositionalEmbedding": PositionalEmbedding,
            "TransformerDecoderLayer": TransformerDecoderLayer,
        },
        compile=False,
    )


@st.cache_resource(show_spinner=False)
def load_feature_extractor(feature_extractor_path: str):
    return load_model(feature_extractor_path, compile=False)


@st.cache_data(show_spinner=False)
def load_tokenizer(tokenizer_path: str):
    with open(tokenizer_path, "rb") as f:
        return pickle.load(f)


# ==========================
# Image preprocessing & caption generation
# ==========================

def preprocess_image(file, img_size: int = 224):
    file.seek(0)
    image = Image.open(BytesIO(file.read())).convert("RGB")
    image_resized = image.resize((img_size, img_size))
    image_array = np.array(image_resized, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array, image_resized


def generate_caption(image_features, caption_model, tokenizer, max_length: int = MAX_LENGTH):
    in_text = "startseq"
    for _ in range(max_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence], maxlen=max_length)
        yhat = caption_model.predict([image_features, sequence], verbose=0)
        yhat_index = np.argmax(yhat)
        word = tokenizer.index_word.get(yhat_index, None)
        if word is None:
            break
        in_text += " " + word
        if word == "endseq":
            break
    return in_text.replace("startseq", "").replace("endseq", "").strip()


# ==========================
# CSS
# ==========================

def inject_css():
    st.markdown(
        """
        <style>
            /* hide deploy button */
            div[data-testid="stDeployButton"] {
                display: none !important;
            }

            body {
                background: linear-gradient(-45deg, #0f172a, #1e293b, #0f172a, #020617);
                background-size: 400% 400%;
                animation: gradientBG 18s ease infinite;
            }
            @keyframes gradientBG {
                0% {background-position: 0% 50%;}
                50% {background-position: 100% 50%;}
                100% {background-position: 0% 50%;}
            }

            .block-container {
                padding-top: 2.5rem !important;
            }

            .glass-card {
                background: rgba(15, 23, 42, 0.82);
                border-radius: 22px;
                padding: 20px 22px;
                border: 1px solid rgba(148, 163, 184, 0.25);
                box-shadow: 0 24px 60px rgba(15, 23, 42, 0.85);
                backdrop-filter: blur(18px);
            }

            .stButton>button {
                border-radius: 999px;
                padding: 0.7rem 1.9rem;
                background: radial-gradient(circle at 10% 20%, #6366f1 0%, #22d3ee 35%, #0ea5e9 90%);
                color: #0f172a;
                font-weight: 700;
                border: none;
                box-shadow: 0 14px 40px rgba(56, 189, 248, 0.45);
            }

            .caption-text {
                font-size: 1.05rem;
                color: #e2e8f0;
                text-align: center;
                margin-top: 0.6rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==========================
# Streamlit App
# ==========================

def main():
    inject_css()

    # quick sanity text – if you don't see this, the script crashed
    st.write("App loaded")

    header_col, info_col = st.columns([1.4, 1])
    with header_col:
        st.markdown(
            """
            <h1 style="color:#e2e8f0; margin-bottom:0.2rem;">
                CapGen
            </h1>
            <p style="color:#94a3b8; margin-top:0.2rem; font-size:0.95rem;">
                Upload an image and let a vision–language Transformer generate a caption for it.
            </p>
            """,
            unsafe_allow_html=True,
        )
    with info_col:
        st.markdown(
            """
            <p style="color:#a5b4fc; font-size:0.9rem; text-align:right;">
                Processing runs locally on your machine.<br/>
                No images are stored on disk.
            </p>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br/>", unsafe_allow_html=True)

    uploader_col, preview_col = st.columns([1.05, 1])

    with uploader_col:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("Upload an image")
        uploaded_image = st.file_uploader(
            "Drop an image here or browse",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
        )
        generate_clicked = st.button("Generate Caption", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_image and generate_clicked:
        model_path = "models/cnn_transformer_caption_model.keras"
        tokenizer_path = "models/tokenizer.pkl"
        feature_extractor_path = "models/feature_extractor.keras"

        caption_model = load_caption_model(model_path)
        feature_extractor = load_feature_extractor(feature_extractor_path)
        tokenizer = load_tokenizer(tokenizer_path)

        with st.spinner("Crafting your caption..."):
            image_array, preview_image = preprocess_image(uploaded_image)
            image_features = feature_extractor.predict(image_array, verbose=0)
            caption = generate_caption(image_features, caption_model, tokenizer)

        with preview_col:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("Result")
            st.image(preview_image, use_container_width=True)
            st.markdown(
                f"<div class='caption-text'>“{caption or 'Caption unavailable'}”</div>",
                unsafe_allow_html=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)
    elif uploaded_image:
        with preview_col:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.subheader("Preview")
            st.image(uploaded_image, use_container_width=True, caption="Ready to caption")
            st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
