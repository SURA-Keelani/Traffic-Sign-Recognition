# Reconstruction notes

Original repository: seven files at main commit fbf73c02b687b27a2051f0ecb99397d8f939efe5.
All seven original blobs are retained without modification, organized under
docs/original, legacy/code and models/legacy.

## Original problems
- No README, dependency manifest, modular pipeline or runnable application.
- Notebook hard-coded an absolute Codespaces dataset path.
- Camera resized to 64×64, while the saved CNN expects 43×43 RGB.
- The camera mapped class 20 to Stop, 39 to right, 40 to left and 41 to forward;
  none is correct. All 43 labels now use canonical IDs.
- Notebook random validation split may mix adjacent frames; new training split
  groups sign tracks. The official test manifest remains separate.
- Original .zip is a Keras model container containing metadata.json, config.json,
  model.weights.h5. Its Git blob SHA is 7b5739f4efea6e5a5f70026300817d6e5b45328c.
  Its config confirms input (None,43,43,3), 43 softmax outputs, Keras 3.5.0.
- Physical hardware source was not available. New simulation is text-only.

## Verification
Python syntax compilation and six lightweight unit tests passed in the
development environment, including archive recovery with byte-for-byte
comparison. The model archive's Git blob hash matched the original.
Subsequent Windows verification on December 27, 2026 confirmed the recovered model loaded in TensorFlow, evaluated the official GTSRB test manifest (12,630 samples; 97.31% accuracy), and ran Streamlit successfully. Four uploaded sign examples and one camera snapshot were classified correctly. The test metrics and confusion matrix are committed under results/legacy_classifier. The fresh training pipeline and continuous webcam CLI have not yet been run end to end. The archive's exact training lineage remains unknown.
