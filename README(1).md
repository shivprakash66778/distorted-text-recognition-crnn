# Distorted Text Recognition using CRNN

A deep learning OCR pipeline for recognizing distorted visual text sequences from noisy CAPTCHA-style images. The project uses a Residual CNN for feature extraction, a Bidirectional LSTM for sequence learning, and CTC loss for alignment-free text recognition.

## Project Overview

Modern OCR systems often struggle when text is affected by noise, blur, occlusion, overlapping symbols, shape deformation, or irregular spacing. This project addresses the task of reconstructing 6-character text sequences from distorted grayscale images.

The objective is to predict the correct ordered character sequence from each input image and generate a submission file in the required format:

```csv
image,prediction
test-0.png,AXU323
test-1.png,BT91KD
```

## Problem Statement

Given a distorted image containing a hidden text sequence, the model must predict the exact character sequence present in the image.

The dataset contains:

- Training images with corresponding labels
- Test images without labels
- Fixed-length 6-character target sequences
- Distortions such as background noise, blur, visual artifacts, occlusion, random patches, and irregular alignment

## Approach

The problem was treated as an OCR sequence recognition task rather than a fixed-position character classification task. Since characters may shift, overlap, or vary in spacing, the model predicts a sequence using CTC loss instead of requiring exact character-level segmentation.

### Pipeline

1. Load and verify dataset paths
2. Clean corrupted labels caused by spreadsheet formatting
3. Build vocabulary from valid labels
4. Visualize sample distorted images
5. Create image-label data pipeline using MLTU
6. Apply image resizing and label indexing
7. Train a CRNN-style deep learning model
8. Evaluate using CER, WER, and exact-match sanity checks
9. Decode test predictions using CTC decoding
10. Post-process short CTC outputs to ensure valid 6-character predictions
11. Generate final submission CSV

## Model Architecture

The final architecture is a CRNN-style model:

- **Input:** 50 × 200 × 3 image
- **Rescaling Layer:** Normalizes pixel values inside the model
- **Residual CNN Blocks:** Extract robust spatial features from distorted characters
- **Reshape Layer:** Converts CNN feature maps into sequential representations
- **Bidirectional LSTM:** Learns left-to-right and right-to-left dependencies
- **Dense Softmax Layer:** Predicts character probabilities over time steps
- **CTC Loss:** Trains the model without explicit character segmentation

### Model Summary

| Component | Purpose |
|---|---|
| Residual CNN | Visual feature extraction |
| Batch Normalization | Stable training |
| Dropout | Regularization |
| BiLSTM | Sequence learning |
| CTC Loss | Alignment-free OCR training |

Total parameters: approximately **941K**.

## Training Strategy

The model was trained from scratch for 100 epochs using:

- Optimizer: Adam
- Learning rate: 1e-4
- Batch size: 32
- Dropout: 0.1
- Loss: CTC Loss
- Metrics: Character Error Rate and Word Error Rate
- Checkpointing: Best and last models saved regularly to Google Drive

Two checkpoints were maintained:

```text
best_model_fresh.keras
last_model_fresh.keras
```

This ensured that training progress was not lost even if the Colab runtime disconnected.

## Results

The final model completed 100 epochs successfully.

Final validation performance:

| Metric | Value |
|---|---:|
| Validation CER | 0.0906 |
| Validation WER | 0.1720 |
| Validation Loss | 0.0597 |

A sanity check on 30 random labelled images gave:

```text
Exact Match: 30 / 30
```

This confirmed that the trained model was producing reliable sequence predictions on known samples.

## Post-processing

CTC decoding occasionally produced predictions shorter than 6 characters due to repeated-character collapse. Since all target labels are fixed-length 6-character sequences, a forced length-6 decoder was applied only to invalid-length predictions.

Before post-processing:

```text
Length 6: 4953 predictions
Length 5: 41 predictions
Length 4: 6 predictions
```

After post-processing:

```text
Length 6: 5000 predictions
```

## Final Submission

The final submission file contains 5000 rows with two columns:

```text
image,prediction
```

Final file name:

```text
submission_Shiv_23112092.csv
```

## Repository Structure

```text
.
├── Distorted_Text_Documented_Final.ipynb
├── submission_Shiv_23112092.csv
├── README.md
└── models/
    ├── best_model_fresh.keras
    └── last_model_fresh.keras
```

The dataset is not included in this repository due to size constraints. Place the dataset in the expected directory structure before running the notebook.

Expected dataset structure:

```text
cig_ps/
├── train_images/
├── test_images/
└── train-labels.csv
```

## How to Run

1. Open the notebook in Google Colab.
2. Mount Google Drive if using saved checkpoints.
3. Upload or extract the dataset to:

```text
/content/data/cig_ps
```

4. Run the notebook cells sequentially.
5. Train the model or load the saved checkpoint.
6. Generate the final submission CSV.

## Key Learnings

- CTC loss is effective when character positions are not perfectly aligned.
- Residual CNN layers help extract stable visual features from noisy and distorted text.
- BiLSTM improves sequence understanding by using both forward and backward context.
- Checkpointing to Drive is essential for long Colab training sessions.
- Post-processing is useful for handling rare CTC decoding edge cases.

## Tech Stack

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Pandas
- Matplotlib
- MLTU
- Google Colab

## Author

**Shiv Prakash Vishwari**  
Enrollment No.: **23112092**  
IIT Roorkee
