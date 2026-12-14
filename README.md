# Hand-Gesture Audio Control

**EE460 · Leire Lizarralde**

Control a local audio file using five hand gestures and a standard webcam. A custom convolutional neural network (CNN) predicts hand landmarks, and an RBF support vector machine (SVM) classifies the gesture. An audio controller maps stable predictions to playback and effect changes.

An optional AI agent uses a language model accessed through OpenRouter to guide CNN training experiments.

## 1. How it works

1. Capture and mirror a webcam frame.
2. Crop the placement box, resize it to **128 × 128 RGB**, and scale pixel values to **[0, 1]**.
3. Predict **21 two-dimensional landmarks**, or **42 coordinates**, using the CNN.
4. Normalize the landmarks and classify the gesture using the saved scaler–SVM pipeline.
5. Require a consistent prediction for a short period before applying an audio command.

Audio processing runs separately from the webcam loop. The application processes a local audio file, rather than Spotify or system-wide audio.

### Gesture controls

| Gesture label | Audio action |
| --- | --- |
| `stop` | Increase playback speed |
| `fist` | Reset settings |
| `palm` | Enable low-pass filtering |
| `thumb_index` | Enable echo |
| `no_gesture` | No effect |

The class name `no_gesture` refers to natural hand poses in the dataset, and it does not establish that no hand is present in the webcam frame.

## 2. Setup

The project was developed locally on macOS using Python 3.12. It requires a webcam and an audio output device.

Clone the source code and enter the repository:

```bash
git clone https://github.com/lizarral/Lizarralde_EE460PROJECT.git
cd Lizarralde_EE460PROJECT
```
Install the Python packages used by the application and evaluation scripts:

```bash
python3 -m pip install torch numpy scipy scikit-learn joblib Pillow matplotlib opencv-python soundfile sounddevice certifi
```

### Required local assets

Dataset images, trained model files, generated experiment folders, and audio are excluded from the source-code submission. Cloning the repository alone therefore does not provide a ready-to-run trained application. Supply the assets below and match their paths to the settings in the scripts.

| Asset | Expected location |
| --- | --- |
| Audio file | `data/audio/song.wav` |
| Gesture classifier | `models/svm_6k.joblib` |
| Agent-tuned CNN | `models/agent_run_01/trial_01/model/cnn_best.pt` |
| Expanded dataset, when training or evaluating | `data/hagrid_subset/subset_40k/` |

The webcam application needs the selected model files and audio, but does not need the training dataset. CNN checkpoints must be loaded with the architecture that produced them; checkpoints trained with batch normalization require the corresponding model definition.

## 3. Code guide

| File or folder | Purpose |
| --- | --- |
| `RUN_PROJECT.sh` | Launch the webcam/audio application |
| `webcam.py` | Capture frames, preprocess crops, run inference, and pass predictions to the audio controller |
| `interface.py` | Draw the placement box, landmarks, preview, and status text |
| `audio_control.py` | Apply gesture stability rules and process audio playback/effects |
| `landmark_detection/cnn_model.py` | Define the landmark CNN architecture |
| `landmark_detection/cnn_train.py` | Train the CNN and save checkpoints using validation loss |
| `landmark_detection/optimize_cnn.py` | Coordinate AI-guided training experiments |
| `gesture_classification/landmark_features.py` | Convert landmarks into normalized classifier features |
| `gesture_classification/svm/` | SVM training scripts |
| `gesture_classification/logistic_regression/` | Logistic regression training scripts |
| `data/prepare_crops.py` | Create hand crops and transform their annotated coordinates |
| `evaluation/check_splits.py` | Check for missing or overlapping user/source-image IDs across splits |
| `evaluation/compare_classifiers.py` | Compare six saved classifiers on annotated test landmarks |
| `evaluation/compare_cnns.py` | Compare CNN landmark error and CNN–SVM gesture performance on test crops |
| `evaluation/compare_pca.py` | Fit classifier variants with fewer components and evaluate them on test data |
| `run_agent.sh` | Launch the experiment controller with its configured limits |

## 4. Run the webcam application
From the repository root:

```bash
bash RUN_PROJECT.sh
```

Before running, check the CNN, SVM, audio, and camera settings used by the launch script and `webcam.py`, and allow camera access if computer requests it.

- Keep the **whole hand inside the placement box**.
- Hold the gesture steady until the displayed prediction stabilizes.
- Press **S** to save a sample, or **Q / Esc** to quit.

The display shows the predicted gesture, landmark positions, and current audio state. There is no automatic hand-presence detector, so an empty box may still produce a gesture prediction.

## 5. Dataset and CNN training

The project uses a five-class subset of [HaGRID](https://github.com/hukenovs/hagrid): `fist`, `palm`, `stop`, `thumb_index`, and `no_gesture`.

| Split | Hands per class | Total hands |
| --- | ---: | ---: |
| Training | 6,000 | 30,000 |
| Validation | 1,000 | 5,000 |
| Test | 1,000 | 5,000 |

The `subset_40k` folder name describes the **combined total**, rather than 40,000 training examples. Each split has a JSON manifest and its crop images. Every manifest record provides an image path, landmark targets, a gesture label, and source identities.

`prepare_crops.py` creates square hand crops with extra space and adjusts landmark coordinates to the crop. The split check reported no shared user IDs or source-image IDs between training, validation, and test sets. HaGRID's supplied hand landmarks are automatically generated annotations, rather than independent manual landmark measurements.

Example training command:

```bash
python3 -u landmark_detection/cnn_train.py \
  --data data/hagrid_subset/subset_40k \
  --output models/cnn_new_experiment \
  --epochs 20 \
  --batch-size 16 \
  --learning-rate 0.001 \
  --brightness 0.2 \
  --contrast 0.2
```

Use a **new output folder** for each training run. Training uses Adam and Smooth L1 loss, retains the checkpoint with the lowest validation loss, and supports early stopping. Brightness/contrast augmentation is applied to training images only.

## 6. AI-guided experiments

Run:

```bash
bash run_agent.sh
```

The shell script requests an OpenRouter API key if it is not already available. The environment-variable name must match the Python code: `OPENROUTER_API_KEY` in the renamed version, or `QWEN_API_KEY` in the original version. Keep the actual key out of committed files.

The controller:

1. Checks the dataset and evaluates the saved baseline.
2. Sends validation metrics, available learning curves, and permitted settings to the hosted language model.
3. Validates the proposed settings and launches local CNN training.
4. Evaluates the new CNN using the same fixed SVM and returns the results to the agent.
5. Continues or stops, recording the best evaluated checkpoint by validation pipeline macro F1.

The original search space is:

| Setting | Allowed values |
| --- | --- |
| Learning rate | `0.0003`, `0.001`, `0.003` |
| Brightness strength | `0.0`, `0.1`, `0.2`, `0.3` |
| Contrast strength | `0.0`, `0.1`, `0.2`, `0.3` |

The language model plans experiments; **CNN training runs locally**. OpenRouter routes requests to a hosted model, and the served model can vary between decisions. The recorded successful optimization used different hosted models across its two decisions.

`--max-trials 2` permits **up to two new training experiments**; the agent may stop earlier. Change the run's output folder before launching a new experiment. Provider timeouts can interrupt decisions without indicating a CNN training failure.

The agent uses **validation data**, never test scores, to guide its decisions. Its recorded decisions and metrics are retained in the selected experiment folder.

## 7. Final evaluation

Run these from the repository root, or use the editor's Run button:

```bash
python3 evaluation/compare_classifiers.py
python3 evaluation/compare_cnns.py
python3 evaluation/compare_pca.py
```

The final evaluation scripts score on **`test.json`**, save **PNG plots only**, and run without progress prints. Read and update the paths at the top of `compare_cnns.py` before running it. The classifier and PCA scripts also accept optional path arguments.

| Comparison | What it evaluates |
| --- | --- |
| Classifiers | Saved logistic regression and SVM pipelines trained with 1k, 3k, and 6k hands per class, using annotated test landmarks |
| CNNs | Landmark error and gesture macro F1, using the same test crops and one fixed SVM |
| PCA | 2, 5, 10, and 20 components versus all 42 features; scaling and PCA are fitted on training data only |

Only the PCA comparison fits new experimental pipelines; it does not overwrite the saved original classifiers. The CNN comparison requires matching model architectures. None of these scripts trains the CNNs.

Default plot folders in the final versions:

- Classifiers: `results/final_classifier_test/`
- CNNs: `results/cnn_metrics_01/`
- PCA: `results/final_pca_test/`

### Reported CNN test results

The same fixed SVM was used for all four CNNs.

| CNN configuration | Mean landmark error, pixels ↓ | Pipeline macro F1 ↑ |
| --- | ---: | ---: |
| 5,000 training hands | 8.75 | 0.9334 |
| 30,000 training hands | 7.18 | 0.9592 |
| 30,000 training hands + augmentation | 7.05 | 0.9679 |
| 30,000 training hands + agent-tuned settings | **6.42** | **0.9735** |

Landmark error is measured in **128 × 128 crop pixels**. Pipeline macro F1 averages gesture F1 equally across the five classes. These are dataset test results, not measured live-webcam accuracy. Full end-to-end latency was not measured.

## 8. Limitations and future work

- Webcam lighting, background, hand scale, and placement can differ from the prepared crops.
- CNN landmark errors reduce gesture accuracy, particularly for palm versus stop.
- A fixed placement box requires manual positioning and cannot establish hand presence.
- The stability gate reduces brief fluctuations but introduces intentional command delay.
- PCA was investigated separately and is not used in the final webcam pipeline.
- Future work includes automatic hand detection, broader user/environment testing, latency measurements, and continuous audio-parameter control.

## 9. References and acknowledgements

- [HaGRID dataset and annotations](https://github.com/hukenovs/hagrid)
- [Human-Machine Ritual: Synergic Performance through Real-Time Motion Recognition](https://arxiv.org/abs/2511.02351)
- [Unlocking Interactive AI with MediaPipe: A Comprehensive Guide](https://medium.com/@bragadeeshs/unlocking-interactive-ai-with-mediapipe-a-comprehensive-guide-5ff31fcb3578)
- [Hand Gesture Recognition with 3D CNN: Part 1](https://medium.com/adventures-with-deep-learning/hand-gesture-recognition-with-3d-cnn-part-1-63db0a2f91c9)

AI tools assisted with drafting and refining parts of the implementation, evaluation scripts, webcam functionality, experiment controller, documentation, and debugging. Online tutorials and discussions also informed development. 
