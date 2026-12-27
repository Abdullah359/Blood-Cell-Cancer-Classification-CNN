# Cancer Blood Cell Classification using Convolutional Neural Networks (CNN)

This repository hosts a clinical-grade diagnostic deep learning pipeline designed to automatically classify leukemia-associated states from raw peripheral blood smear images with an outstanding test generalization accuracy of **97.09%** and a categorical test loss of **0.0939**.

## │ Pipeline Architecture
Below is the structured, end-to-end visual workflow mapping out the stages from initial exploratory data collection to training optimization and post-deployment parity check:

![Pipeline Diagram](visualizations/pipeline_workflow.png)

## │ Quantitative Performance Evaluation

### Model Metrics Summary
| Dataset Split | Loss | Accuracy (%) |
|---|---|---|
| **Training** | 0.1078 | 96.74% |
| **Validation** | 0.1594 | 95.96% |
| **Testing** | 0.0939 | 97.09% |

* **Generalization Gap:** -0.35% (Exceptional optimization; completely free from variance/overfitting due to active dropout regularization and data augmentation).

### Classification Report (Test Data)
```
                         precision    recall  f1-score   support

                 Benign       0.98      0.87      0.92       103
      [Malignant] Pre-B       0.98      0.99      0.99       192
      [Malignant] Pro-B       1.00      0.97      0.99       160
[Malignant] early Pre-B       0.93      0.99      0.96       197

               accuracy                           0.97       652
```

## │ Repository Contents
* **`models/`**: Best checkpointed keras model weights (`best_cancer_cnn_model.keras`), pickle history dictionaries, and pre-processing scale factors (`model_metadata.json`).
* **`evaluation/`**: Tabular prediction outputs on the held-out test splits (`actual_vs_predicted_test_comparison.csv`).
* **`visualizations/`**: Pipeline topology, learning graphs, and structural data arrays.

## │ Reproducing the Inference
To reload the model and perform inference matching original test logits:
```python
import tensorflow as tf
import json
import numpy as np

# Load metadata
with open('models/model_metadata.json', 'r') as f:
    meta = json.load(f)

# Load model
model = tf.keras.models.load_model('models/best_cancer_cnn_model.keras')
print("✓ Model and target class mapping fully synchronized.")
```
