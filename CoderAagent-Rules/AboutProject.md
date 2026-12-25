# Project: RealVoice (The ElevenLabs Killer)

## 1. Executive Summary
**RealVoice** is an open-source, commercial-grade Text-to-Speech (TTS) system designed to surpass ElevenLabs v4 in hyper-realistic, emotional human voice generation. 
The project is divided into three distinct phases:
1. **Phase 1 (Current Focus):** Ultimate Realism. Beating ElevenLabs v4 in voice quality, emotional depth, and natural flow.
2. **Phase 2:** Extreme Cost Reduction. Making inference 90-98% cheaper than ElevenLabs.
3. **Phase 3:** Extreme Speed. Achieving 20x faster inference speeds for real-time applications.

---

## 2. Phase 1: Ultimate Realism (Current Focus)
**Goal:** Generate voice that is indistinguishable from a real human, capturing biological imperfections, raw emotions, and seamless flow.

### 2.1 Core Architecture
- **Base Model:** F5-TTS (Flow-Matching / Diffusion Transformer). 
- **Why:** Autoregressive models (like Chatterbox) suffer from "stitching" issues in long-form audio. F5-TTS uses Flow-Matching to paint the entire audio spectrum simultaneously, resulting in a "liquid" and seamless flow without digital cuts.
- **License:** MIT (Fully open-source and commercial-friendly).

### 2.2 Data Curation Strategy (The "Raw + Ancient Science" Approach)
Standard TTS uses clean, studio-recorded data, which makes AI sound robotic. We will use a hybrid data strategy:
- **90% Raw, In-the-Wild Data:** Unscripted podcasts, candid interviews, and raw emotional recordings. We want breaths, vocal fry, stutters, and natural pauses.
- **10% Clean Data:** High-quality audiobooks to prevent "Catastrophic Forgetting" (ensuring the model doesn't lose its ability to speak clearly when not emotional).
- **Ancient Indian Voice Science Integration (Data Filtering & DSP):** We will use principles from ancient texts to guide our data selection and post-processing:
  - *Sangitaratnakara (Micro-tremors/Gamaka):* Data must contain natural 4-6Hz vocal tremors.
  - *Paniniya Shiksha (Glottal Stops/Abhinidhana):* Data must capture the sharp biological "clicks" between vocal cord transitions.
  - *Natyashastra (Sub-glottal Pressure/Prana):* Data must reflect throat constriction during fear/anxiety.

### 2.3 Fine-Tuning Pipeline (LoRA on DiT)
We will not train the whole model. We will use **LoRA (Low-Rank Adaptation)** on the Diffusion Transformer (DiT) backbone.
- **Target Modules:** Attention layers (`to_q`, `to_k`, `to_v`, `to_out.0`).
- **Hardware:** Optimized for Colab/Kaggle Free Tier (16GB VRAM) using `fp16` and `gradient_accumulation`.
- **Custom Loss Function (Crucial):** 
  - Standard Mel-Spectrogram Loss causes "over-smoothing" (robotic sound).
  - **Our Fix:** Add a **Multi-Resolution STFT (Perceptual) Loss** weighted at 0.1. This forces the model to learn high-frequency biological details (breaths, vocal fry) instead of smoothing them out.

### 2.4 Inference & DSP Polish (The Final 1%)
- **Sliding Window Context:** To fix ElevenLabs' "stitching" issue, the inference script will pass the last 2 seconds of the previous audio chunk as an audio prompt for the next chunk, ensuring seamless long-form flow.
- **DSP Hook:** A post-processing hook will be injected before saving the `.wav` file to apply:
  - Glottal stop injection (at sentence boundaries).
  - Pink Noise floor (to eliminate "digital silence").
  - Asymmetric energy decay (for sudden emotional shifts).

---

## 3. Phase 2: Extreme Cost Optimization (Future)
**Goal:** Reduce inference cost by 90-98% compared to ElevenLabs.
- **Quantization:** Convert model weights to INT8/INT4 without losing perceptual quality.
- **Knowledge Distillation:** Distill the 500M parameter F5-TTS into a smaller 100M parameter "Nano" model.
- **Efficient Hosting:** Use vLLM or TGI with continuous batching for high-throughput API serving.

---

## 4. Phase 3: Extreme Speed Optimization (Future)
**Goal:** Achieve 20x faster real-time factor (RTF).
- **Speculative Decoding:** Use a small draft model to predict tokens, verified by the large model.
- **ONNX / TensorRT Export:** Convert the PyTorch DiT model to optimized inference engines.
- **Step Reduction:** Reduce diffusion sampling steps from 32 to 4-8 using Consistency Distillation.

---

## 5. Immediate Next Steps for the AI Agent
1. **Analyze the Forked Repo:** Understand the current F5-TTS directory structure.
2. **Modify Loss Function:** Implement the Multi-Resolution STFT Loss in the training loop.
3. **Build Data Pipeline:** Write `tools/preprocess_raw_emotional_data.py` (Demucs -> Whisper-v3-turbo -> Silero VAD -> F5-TTS format).
4. **Add Inference Hook:** Add the `apply_custom_dsp_polish()` placeholder in the inference script.
5. **Create LoRA Config:** Set up the YAML config for 16GB VRAM fine-tuning.
