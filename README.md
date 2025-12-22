# 🖼️ CapGen - Image Caption Generator using Deep Learning

An **end-to-end Image Caption Generator** that automatically generates **natural language descriptions** for images using **Computer Vision + NLP** techniques.

This project combines a **CNN-based image encoder** with an **RNN/Transformer-based text decoder** to understand visual content and generate meaningful captions.

---

## 🚀 Features

- 📷 Image feature extraction using a pre-trained CNN
- 🧠 Sequence modeling for caption generation
- 📝 Generates human-like captions for unseen images
- 📊 Evaluates caption quality using similarity-based metrics
- 🧪 Notebook for experimentation + Python scripts for deployment
- 🌐 Easily extensible to web or API-based applications

---

## 🏗️ Project Architecture

```
Image-Caption-Generator/
│
├── models/
│   ├── cnn_transformer_caption_model.keras
│   ├── feature_extractor.keras
│   ├── image-caption-generator.ipynb
│   └── tokenizer.pkl
│
├── main.py                 # Inference script
├── requirements.txt        # Dependencies
└── README.md
```

---

## 🧠 Model Overview

### 🔹 Image Encoder
- Pre-trained **DenseNet201** (trained on ImageNet)
- Extracts 1920-dimensional feature vectors from images
- Uses Global Average Pooling layer output

### 🔹 Caption Decoder
- **Transformer-based decoder** with:
  - Positional embeddings for sequence understanding
  - Multi-head self-attention (causal masking)
  - Cross-attention with image features
  - Feed-forward network
- Generates captions word-by-word autoregressively

### 🔹 Workflow
1. Input image → preprocessed to 224×224
2. Feature extraction via DenseNet201 → 1920-D vector
3. Transformer decoder processes image features + partial caption
4. Greedy decoding generates caption until `endseq` token

---

### 📝 Generated Caption
```
"A dog running through a grassy field on a sunny day."
```

> **Note:** The model was trained on the Flickr8k dataset with ~8,000 images and multiple captions per image.

---

## 🧪 Evaluation

The model was trained for 6 epochs with:
- **Training samples:** 34,385 image-caption pairs
- **Validation samples:** 6,070 image-caption pairs
- **Loss function:** Sparse Categorical Crossentropy
- **Optimizer:** Adam
- **Callbacks:** Early stopping, ReduceLROnPlateau, ModelCheckpoint

Training stopped early at epoch 6 with:
- **Best validation loss:** 3.75104 (epoch 1)
- Model weights restored to best checkpoint

The model uses greedy decoding for caption generation during inference.

---

## ▶️ Usage

### Run the Streamlit Web App

```bash
streamlit run main.py
```

The app will open in your browser at `http://localhost:8501`

### Features:
- Upload images (JPG, JPEG, PNG)
- Real-time caption generation
- Modern glassmorphism UI with animated gradient background
- No data storage - all processing happens locally

---

## 🧪 Jupyter Notebook

For complete training pipeline and experimentation, see:

```
models/image-caption-generator.ipynb
```

The notebook includes:
- Dataset loading from Flickr8k
- Text preprocessing and tokenization
- DenseNet201 feature extraction
- Custom Transformer decoder implementation
- Training with callbacks (EarlyStopping, ReduceLROnPlateau)
- Caption generation and visualization

> ⚠️ **Training was performed on Kaggle GPU **
> Adjust batch size and model parameters based on your hardware.

---

## 🌐 Future Improvements

* Implement beam search for better caption quality
* Add BLEU / CIDEr / METEOR evaluation metrics
* Fine-tune with larger datasets (MSCOCO, Conceptual Captions)
* Experiment with Vision Transformers (ViT) as encoder
* Add temperature control for caption diversity
* Support batch image processing
* Deploy as REST API using FastAPI
* Multi-language caption generation

---

## 🧑‍💻 Tech Stack

* **Python 3.x**
* **TensorFlow/Keras** - Deep learning framework
* **DenseNet201** - Pre-trained CNN for feature extraction
* **Transformer Architecture** - Custom decoder with multi-head attention
* **Streamlit** - Interactive web interface
* **NumPy** - Numerical computations
* **Pillow** - Image processing
* **Scikit-learn** - Train-test splitting
* **Matplotlib** - Visualization

---

## 📌 Key Learnings

* **Multimodal AI:** Combining vision (CNN) and language (Transformer) models
* **Transformer Decoders:** Implementing multi-head attention and positional embeddings
* **Transfer Learning:** Leveraging pre-trained DenseNet201 for feature extraction
* **Sequence Generation:** Autoregressive caption generation with greedy decoding
* **Data Pipeline:** Custom data generators for memory-efficient training
* **Production Deployment:** Building interactive ML applications with Streamlit

---
