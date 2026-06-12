# ============================================================
#  ISL RECOGNITION SYSTEM — COMPLETE PROJECT DOCUMENTATION
# ============================================================
#
#  Project : Indian Sign Language (ISL) Real-Time Recognition
#  Author  : Mann Saini
#  Stack   : Python · OpenCV · MediaPipe · Scikit-learn
#             CustomTkinter · gTTS · Pygame
#  Dataset : Custom Webcam Dataset (my_isl_dataset.csv)
#            3,000 samples across 10 ISL signs
#
# ============================================================


# ────────────────────────────────────────────────────────────
#  1. PROJECT FILE MAP — ROLE OF EVERY FILE
# ────────────────────────────────────────────────────────────
#
#  File                         Role
#  ──────────────────────────   ──────────────────────────────────────────────────
#  gui_app.py        [MAIN]    The primary application. Premium 3-column
#                               CustomTkinter dashboard with live webcam feed,
#                               dual-hand MediaPipe tracking, real-time ML
#                               inference, advanced filtering & sorting panel,
#                               per-word checkbox filters, confidence slider,
#                               sentence constructor, filtered log, session
#                               stats, auto-CLAHE brightness, and async TTS.
#
#  collect_data.py              Interactive Data Collection Studio. Opens a
#                               GUI that guides you through recording 300
#                               webcam frames per word. MediaPipe extracts
#                               21 hand landmarks (x,y,z) per hand and saves
#                               them to my_isl_dataset.csv.
#
#  train_custom.py   [TRAIN]   Trains the MLPClassifier neural network on
#                               my_isl_dataset.csv (your personal webcam data).
#                               Applies wrist-subtraction + landmark-9 division
#                               normalization, stratified train/test split,
#                               early stopping, and L2 regularization.
#                               Outputs: isl_model.pkl
#
#  train_csv.py                 Bulk trainer for the large 1.2GB INCLUDE
#                               dataset (272,376 samples, 262 words). Used
#                               for experimental or full-dictionary retraining.
#
#  run_isl_app.py               Legacy prototype using raw cv2.imshow() instead
#                               of CustomTkinter. Retained for reference.
#
#  isl_model.pkl                The serialized AI brain. Contains both the
#                               trained MLPClassifier weights and the
#                               LabelEncoder for class-index-to-word mapping.
#
#  my_isl_dataset.csv           Your custom dataset. 3,000 rows x 127 columns
#                               (class_name + 63 left-hand + 63 right-hand
#                               coordinates).
#
#  landmarks_dataset            The original INCLUDE ISL dataset from AI4Bharat
#    .backup_data               (IIT Madras). Renamed to .backup_data after
#                               switching to custom data. Can be restored.
#
#  test_acc.py                  Standalone accuracy evaluator. Loads isl_model.pkl
#                               and prints training vs unseen test accuracy.
#
#  app.py / train_model.py      Early-stage prototype scripts. Superseded by
#  utils.py / webcam_capture.py the current pipeline. Kept for version history.
#
#
# ────────────────────────────────────────────────────────────
#  2. THE 10 VOCABULARY WORDS
# ────────────────────────────────────────────────────────────
#
#   #   Word            Category
#   ─   ──────────      ─────────────────
#   1   Hello           Greeting
#   2   Thank You       Polite phrase
#   3   Yes             Core response
#   4   No              Core response
#   5   Help            Emergency
#   6   Water           Basic need
#   7   Food            Basic need
#   8   Good            Common adjective
#   9   Sorry           Social interaction
#  10   Please          Polite request
#
#
# ────────────────────────────────────────────────────────────
#  3. MODEL USED — MLPClassifier (Multi-Layer Perceptron)
# ────────────────────────────────────────────────────────────
#
#  Library       : scikit-learn (sklearn.neural_network.MLPClassifier)
#  Architecture  : 3 fully-connected hidden layers
#
#       Input Layer    Hidden 1    Hidden 2    Hidden 3    Output
#       [126 features] → [256]   → [128]    → [64]     → [10 classes]
#                       (ReLU)     (ReLU)      (ReLU)     (Softmax)
#
#  Key Hyperparameters:
#       hidden_layer_sizes = (256, 128, 64)
#       max_iter           = 400
#       alpha              = 0.005       (L2 regularization strength)
#       early_stopping     = True        (stops when validation plateaus)
#       validation_fraction= 0.1         (10% held out during training)
#       n_iter_no_change   = 20          (patience before stopping)
#       random_state       = 42          (reproducibility)
#
#  Performance:
#       Training Accuracy  = 98.51%
#       Test Accuracy      = 97.78%
#       Training Samples   = 2,550 (85% of 3,000)
#       Test Samples       = 450   (15% of 3,000)
#       Iterations Ran     = 38    (stopped early at epoch 38/400)
#
#
# ────────────────────────────────────────────────────────────
#  4. WHY WE CHOSE MLPClassifier
# ────────────────────────────────────────────────────────────
#
#  Reason 1 — DATA TYPE MATCH
#       Our input is a 126-dimensional numerical vector of normalized
#       3D coordinates, NOT a raw image. MLPs are purpose-built for
#       structured tabular/numerical data. CNNs would be overkill
#       since we already extracted features via MediaPipe.
#
#  Reason 2 — SPEED
#       Trains in under 60 seconds on 3,000 samples. No GPU required.
#       Runs on any student laptop with a basic CPU.
#
#  Reason 3 — REAL-TIME INFERENCE
#       predict_proba() executes in < 1ms per frame, enabling 60 FPS
#       live classification without any lag.
#
#  Reason 4 — PROBABILITY OUTPUT
#       predict_proba() returns a full confidence distribution across
#       all 10 classes (e.g., [0.02, 0.01, 0.92, ...]), which powers
#       the confidence bar, threshold slider, and filtering system.
#
#  Reason 5 — SIMPLICITY
#       Entire model fits in a single .pkl file (< 2MB). No TensorFlow
#       installation, no CUDA drivers, no Docker containers. One-line
#       load: pickle.load(open('isl_model.pkl', 'rb'))
#
#  Reason 6 — ANTI-OVERFITTING CONTROLS
#       Built-in L2 regularization (alpha), early stopping, and
#       validation splitting prevent the model from memorizing
#       training data instead of learning general patterns.
#
#
# ────────────────────────────────────────────────────────────
#  5. ALTERNATIVE MODELS CONSIDERED
# ────────────────────────────────────────────────────────────
#
#  ┌────────────────────┬────────────────────────┬────────────────────────┬─────────────────────────┐
#  │ Model              │ Pros                   │ Cons                   │ Why Rejected            │
#  ├────────────────────┼────────────────────────┼────────────────────────┼─────────────────────────┤
#  │ CNN                │ Excellent for raw       │ Requires raw pixel     │ We use pre-extracted    │
#  │ (Convolutional     │ image classification   │ frames, needs GPU,     │ landmarks, not images.  │
#  │  Neural Network)   │                        │ large data             │ CNN would compare       │
#  │                    │                        │                        │ pixels, not geometry.   │
#  ├────────────────────┼────────────────────────┼────────────────────────┼─────────────────────────┤
#  │ LSTM / RNN         │ Captures temporal      │ Needs video-sequence   │ Our dataset is frame-   │
#  │ (Recurrent         │ motion patterns        │ data, complex to       │ by-frame, not temporal. │
#  │  Neural Network)   │                        │ train, slower          │ No time axis extracted. │
#  ├────────────────────┼────────────────────────┼────────────────────────┼─────────────────────────┤
#  │ Random Forest      │ Fast, interpretable,   │ Poor on high-dim       │ Loses spatial relations │
#  │                    │ no scaling needed      │ continuous float data   │ between 126 landmark    │
#  │                    │                        │ (126 features)         │ coordinates.            │
#  ├────────────────────┼────────────────────────┼────────────────────────┼─────────────────────────┤
#  │ SVM                │ Excellent decision     │ Very slow training     │ Memory-intensive with   │
#  │ (Support Vector    │ boundaries for small   │ on large datasets,     │ 126 features. Training  │
#  │  Machine)          │ datasets               │ memory intensive       │ time 10x slower.        │
#  ├────────────────────┼────────────────────────┼────────────────────────┼─────────────────────────┤
#  │ KNN                │ Zero training time,    │ Extremely slow at      │ With 3,000 samples,     │
#  │ (K-Nearest         │ simple to implement    │ inference (compares    │ every prediction would  │
#  │  Neighbors)        │                        │ against all samples)   │ lag the webcam feed.    │
#  ├────────────────────┼────────────────────────┼────────────────────────┼─────────────────────────┤
#  │ TensorFlow /       │ More control, GPU      │ Heavy install (2GB+),  │ Unnecessary complexity  │
#  │ Keras MLP          │ acceleration, better   │ requires TensorFlow,   │ for this scale. Sklearn │
#  │                    │ for production deploy  │ more boilerplate code  │ achieves same accuracy  │
#  │                    │                        │                        │ in 1/10th the code.     │
#  └────────────────────┴────────────────────────┴────────────────────────┴─────────────────────────┘
#
#
# ────────────────────────────────────────────────────────────
#  6. FULL DATA PIPELINE (END TO END)
# ────────────────────────────────────────────────────────────
#
#   Webcam Frame (BGR)
#           │
#           ▼
#   cv2.cvtColor → RGB              ← MediaPipe requires RGB input
#           │
#           ▼
#   MediaPipe Hands.process()       ← Detects up to 2 hands
#           │                          Outputs 21 landmarks each
#           ▼
#   Landmark Extraction             ← [lm.x, lm.y, lm.z] × 21 × 2 hands
#           │
#           ▼
#   Normalization                   ← Step 1: Subtract wrist (landmark 0)
#   (Scale-Invariant)               ← Step 2: Divide by distance to
#                                      landmark 9 (palm center)
#           │                       ← Makes predictions independent of
#           ▼                          camera distance
#   126-Feature Vector              ← Left Hand (63) + Right Hand (63)
#           │
#           ▼
#   MLPClassifier.predict_proba()   ← Returns confidence % for all classes
#           │
#           ▼
#   Confidence Gate (slider: 70%)   ← Rejects uncertain predictions
#           │
#           ▼
#   Word Filter (checkboxes)        ← Skips unchecked words
#           │
#           ▼
#   Rolling Buffer (20 frames)      ← Majority vote prevents flickering
#           │
#           ▼
#   Debounce (0.6 sec cooldown)     ← Prevents same word triggering twice
#           │
#           ▼
#   Confirmed Sign → Sentence      ← Appended to sentence builder
#                  → Filtered Log   ← Sorted/filtered log view
#                  → TTS Audio      ← Spoken via gTTS (RAM streaming)
#                  → Stats Update   ← Session analytics refreshed
#
#
# ────────────────────────────────────────────────────────────
#  7. TEXT-TO-SPEECH ARCHITECTURE
# ────────────────────────────────────────────────────────────
#
#  Library : gTTS (Google Text-to-Speech) + pygame.mixer
#  Design  : Audio is streamed into a BytesIO() RAM buffer and
#            played WITHOUT writing any .mp3 file to disk.
#
#     tts = gTTS(text=word, lang='en')
#     fp = io.BytesIO()
#     tts.write_to_fp(fp)                    # Write to RAM
#     fp.seek(0)
#     pygame.mixer.music.load(fp, 'mp3')     # Load from RAM
#     pygame.mixer.music.play()
#
#  Threading : Each TTS call runs in a daemon thread so the
#              GUI never freezes while audio plays.
#
#
# ────────────────────────────────────────────────────────────
#  8. ADVANCED FILTERING & SORTING SYSTEM
# ────────────────────────────────────────────────────────────
#
#  Feature                     Description
#  ─────────────────────────   ───────────────────────────────────────
#  Confidence Slider           Drag from 30% to 99%. AI rejects any
#                              prediction below this threshold.
#
#  Word Filter Checkboxes      Auto-generated for every class the
#                              model knows. Uncheck a word and the
#                              AI will completely ignore that sign.
#
#  Sort Modes (6 options):
#    • Time ↓                  Newest first (default)
#    • Time ↑                  Oldest first
#    • A → Z                   Alphabetical ascending
#    • Z → A                   Alphabetical descending
#    • Confidence ↓            Highest confidence first
#    • Frequency ↓             Most repeated words first
#
#  Pause / Resume              Freeze detection without closing app
#  Clear History               Wipe sentence + log + stats
#  Audio Toggle                Enable/disable TTS voice output
#
#  Session Stats:
#    • Total words detected
#    • Unique words count
#    • Average confidence %
#    • Most frequent word
#
#
# ────────────────────────────────────────────────────────────
#  9. PERFORMANCE SUMMARY
# ────────────────────────────────────────────────────────────
#
#  Metric                    Value
#  ────────────────────────  ──────────────────
#  Model Test Accuracy       97.78%
#  Frame Rate (GUI)          ~60 FPS
#  Vocabulary Size           10 custom words
#  Total Training Samples    3,000
#  Feature Vector Size       126
#  Confidence Threshold      70% (adjustable)
#  Rolling Buffer Size       20 frames
#  Debounce Window           0.6 seconds
#  TTS Method                RAM streaming
#  Low-Light Enhancement     Auto-CLAHE
#  Hand Tracking             Dual-hand (Left+Right)
#
#
# ────────────────────────────────────────────────────────────
#  10. HOW TO RUN THE PROJECT
# ────────────────────────────────────────────────────────────
#
#  Step 1: Collect your own dataset (first time only)
#     python collect_data.py
#
#  Step 2: Train the model on your dataset
#     python train_custom.py
#
#  Step 3: Launch the live recognition dashboard
#     python gui_app.py
#
#
# ────────────────────────────────────────────────────────────
#  11. DEPENDENCIES
# ────────────────────────────────────────────────────────────
#
#  Package             Purpose
#  ──────────────────  ─────────────────────────────────────
#  opencv-python       Webcam capture and image processing
#  mediapipe           Hand landmark detection (21 points)
#  numpy               Vector math and normalization
#  pandas              CSV dataset loading and manipulation
#  scikit-learn        MLPClassifier, LabelEncoder, split
#  customtkinter       Premium dark-mode GUI framework
#  Pillow              Image conversion for CTk display
#  gtts                Google Text-to-Speech
#  pygame              Audio playback engine
#
#  Install all:
#     pip install opencv-python mediapipe numpy pandas scikit-learn customtkinter Pillow gtts pygame
#
# ============================================================
