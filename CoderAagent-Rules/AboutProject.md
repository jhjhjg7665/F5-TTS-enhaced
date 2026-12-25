# Project: RealVoice (The ElevenLabs Killer)

## 1. Executive Summary
**RealVoice** is an open-source, commercial-grade Text-to-Speech (TTS) system designed to surpass ElevenLabs v4 in hyper-realistic, emotional human voice generation. The current development phase focuses exclusively on achieving ultimate realism through advanced architecture and biological signal processing. Future phases will address extreme cost reduction and inference speed optimization.

---

## 2. Core Architecture & Technical Foundation
### 2.1 Base Model: F5-TTS
- **Architecture:** Flow-Matching / Diffusion Transformer (DiT).
- **Rationale:** Autoregressive models suffer from "stitching" artifacts in long-form audio. F5-TTS generates the entire audio spectrum simultaneously via flow-matching, ensuring liquid, seamless transitions without digital cuts.
- **License:** MIT (Commercial-friendly, fully modifiable).

### 2.2 Fine-Tuning Strategy: LoRA on DiT Backbone
- **Method:** Low-Rank Adaptation (LoRA) targeting attention layers (`to_q`, `to_k`, `to_v`, `to_out.0`). Full model training is prohibited due to VRAM constraints.
- **Hardware Constraint:** Must be optimized for Colab/Kaggle Free Tier (16GB VRAM). Mandatory use of `fp16/bf16` mixed precision and gradient accumulation.
- **Custom Loss Function (Non-Negotiable):** 
  - Standard Mel-Spectrogram Loss causes over-smoothing and robotic output.
  - **Requirement:** Training loop MUST include a Multi-Resolution STFT (Perceptual) Loss weighted at 0.1 alongside Mel-Spec loss. This forces the model to retain high-frequency biological details (breaths, vocal fry, glottal clicks).

---

## 3. Data Curation Philosophy: Raw + Ancient Science
Standard TTS relies on clean studio data, resulting in artificial perfection. RealVoice uses a hybrid curation strategy guided by both modern DSP and ancient Indian voice science principles.

### 3.1 Data Composition
- **90% Raw, In-the-Wild Audio:** Unscripted podcasts, candid interviews, raw emotional recordings. Must contain natural imperfections: breaths, vocal fry, stutters, and organic pauses.
- **10% Clean Reference Audio:** High-quality audiobooks or professional narration. Required strictly to prevent Catastrophic Forgetting of standard prosody and clarity.

### 3.2 Ancient Voice Science Integration Guidelines
Data selection and post-processing must adhere to these biological principles:
- **Sangitaratnakara (Micro-tremors/Gamaka):** Audio must preserve natural 4-6Hz vocal tremors inherent in sustained vowels. Flat, stable waveforms are rejected.
- **Paniniya Shiksha (Glottal Stops/Abhinidhana):** Transitions between phonemes and sentences must capture sharp biological "clicks" caused by vocal cord closure/opening. Smooth cross-fades are biologically inaccurate.
- **Natyashastra (Sub-glottal Pressure/Prana):** Emotional states (especially fear/anxiety) must reflect physical throat constriction and sub-glottal pressure buildup, not just pitch modulation.

---

## 4. Inference & Post-Processing Pipeline
### 4.1 Seamless Long-Form Generation
- **Sliding Window Context:** To eliminate stitching artifacts, the inference engine MUST pass the last 2 seconds of the previous audio chunk as an audio prompt for the next chunk. Independent chunk generation is prohibited.

### 4.2 Biological DSP Polish Hook
A dedicated post-processing hook (`apply_custom_dsp_polish`) MUST exist in the inference pipeline before final WAV export. This hook applies:
- Glottal stop injection at sentence boundaries.
- Pink Noise floor generation (-58dB to -52dB) to eliminate digital silence.
- Asymmetric energy decay envelopes for sudden emotional state transitions.

---

## 5. Future Development Roadmap (Technical Reference Only)
*Note: These phases are NOT active. Do not implement unless explicitly instructed. These specifications define the target architecture for future optimization.*

### 5.1 Phase 2: Extreme Cost Optimization (Target: 90-98% Cheaper than ElevenLabs)
- **Quantization:** Convert model weights to INT8/INT4 without losing perceptual quality.
- **Knowledge Distillation:** Distill the 500M parameter F5-TTS into a smaller 100M parameter "Nano" model.
- **Efficient Hosting:** Use vLLM or TGI with continuous batching for high-throughput API serving.

### 5.2 Phase 3: Extreme Speed Optimization (Target: 20x Faster RTF)
- **Speculative Decoding:** Use a small draft model to predict tokens, verified by the large model.
- **ONNX / TensorRT Export:** Convert the PyTorch DiT model to optimized inference engines.
- **Step Reduction:** Reduce diffusion sampling steps from 32 to 4-8 using Consistency Distillation.
