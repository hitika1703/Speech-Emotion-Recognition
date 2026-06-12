# Speech-Emotion-Recognition
## Deep Speech Emotion Recognition (SER) using 1D-CNN

An end-to-end Deep Learning pipeline designed to detect and classify human emotional states from raw speech waveforms. This project leverages a robust 1D Convolutional Neural Network (Conv1D) trained on a massive, multi-source corpus of acoustic data. It is capable of classifying audio into 7 distinct emotion categories:
Angry | Disgust | Fear | Happy | Neutral | Sad | Surprise

### The Datasets: Building a Robust Corpus
A common pitfall in Speech Emotion Recognition is training a model on a single dataset, which causes the network to memorize the acoustic properties of that specific recording room or those specific actors (overfitting). To build a model that genuinely generalizes to real-world audio, this project integrates four benchmark datasets, unifying over 12,000 distinct audio samples.

#### RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)

Profile: 24 professional actors (12 male, 12 female) vocalizing two lexically-matched statements in a neutral North American accent.

Contribution: Provides a highly controlled, baseline acoustic environment with strong emotional intensity variations (normal vs. strong).

#### CREMA-D (Crowd-sourced Emotional Multimodal Actors Dataset)

Profile: 91 actors of diverse ages, ethnicities, and genders performing sentences across various emotional states.

Contribution: Introduces heavy demographic variance and subtle emotional nuances, preventing the model from becoming biased toward specific vocal pitch ranges or accents.

#### TESS (Toronto Emotional Speech Set)

Profile: 2 female actresses (one young, one older) speaking a set of 200 target words in a carrier phrase.

Contribution: Excellent for clear, well-articulated phonetic emotional bounds, specifically adding depth to female vocal registers and age-related vocal changes.

#### SAVEE (Surrey Audio-Visual Expressed Emotion)

Profile: 4 male actors speaking in British English.

Contribution: Injects dialectal and phonetic variance (British vs. North American English), ensuring the model focuses on how the word is spoken (prosody) rather than the accent.

### Feature Engineering: The "Why" Behind the Audio
Raw temporal audio signals (waveforms) contain tens of thousands of data points per second (e.g., 22,050 Hz). Feeding raw audio directly into a neural network introduces massive computational overhead and noise. Instead, we use librosa to extract Acoustic Features—mathematical representations of the sound that capture the "essence" of the voice.

By stacking the following three features, we generate a dense, 2,376-dimensional vector per audio sample.

1. MFCCs (Mel-Frequency Cepstral Coefficients)
What it is: A representation of the short-term power spectrum of a sound, mapped to the "Mel Scale" (which mimics how the human ear perceives frequency).

Why we extract it: MFCCs capture the physical characteristics of the human vocal tract (the throat, tongue, and lips). They act as the "fingerprint" of the voice's timbre. In emotion recognition, MFCCs are the most vital feature because they capture the subtle tonal shifts that occur when a person’s throat tightens (fear/anger) or relaxes (neutral/sadness).

2. RMSE (Root Mean Square Energy)
What it is: A measure of the total magnitude (power/loudness) of the audio signal across time frames.

Why we extract it: Emotion is heavily correlated with volume and dynamic range. High-arousal emotions (like Anger or Happiness) naturally exhibit high RMS energy peaks. Conversely, low-arousal emotions (like Sadness or Disgust) tend to have lower, flatter energy profiles.

3. ZCR (Zero-Crossing Rate)
What it is: The rate at which the audio signal changes from positive to negative (how often the waveform crosses the zero-axis).

Why we extract it: ZCR is an excellent indicator of noisiness and percussive sounds in a signal. It helps the model distinguish between voiced speech (vowels, which have low ZCR) and unvoiced speech (consonants/fricatives like "s", "z", "sh", which have high ZCR). People in states of panic, fear, or surprise often exhibit sharper, more erratic breathing and unvoiced sounds, which ZCR easily detects.

### Data Augmentation: Additive White Noise
To simulate real-world conditions (like a bad microphone or background room static), White Noise Injection is applied dynamically during the extraction phase.

The Benefit: It doubles our dataset size and forces the neural network to learn the core emotional patterns (the signal) rather than memorizing the silence/background static (the noise).

### Model Architecture (1D-CNN)
The project utilizes a customized Deep 1D Convolutional Neural Network (Conv1D) with ~7.19 Million parameters.

#### Why Conv1D?
While traditional 2D-CNNs are often used on visual spectrograms, 1D-CNNs are vastly superior for analyzing sequential, concatenated feature arrays. They act as temporal feature extractors, sliding across the MFCC/ZCR/RMSE vectors to find local acoustic patterns.

Architecture Highlights: 4 stacked Conv1D blocks with diminishing filter sizes (512 ➔ 256 ➔ 256 ➔ 128).

Regularization: Heavy use of BatchNormalization to stabilize learning and Dropout (0.2) layers to prevent overfitting on the training data.

Output: A 512-unit Dense layer feeding into a 7-unit Softmax output for multi-class emotion classification.
