# NeuroLens | Web-Based Brain Tumor Detection System

An academic reconstruction of the lost project. The Flask app compares a CNN and a Deep Convolutional Network (DCN) on one brain MRI slice. Each network produces four class scores and a separate segmentation mask. All inference runs on the local CPU. No API key or cloud service is required.

**Educational use only.** These models have no clinical validation. Do not use them for diagnosis, screening, treatment or reassurance. Use de-identified examples only.

## Run on Windows

Double-click **Start.bat**. The local server opens [http://127.0.0.1:5050](http://127.0.0.1:5050). Leave its console open. Press Ctrl+C there to stop. If the port is occupied, run `.venv\Scripts\python.exe app.py --port 5051 --open` instead.

The supplied models and example images are ready to use. After restoring a backup, Start.bat creates the environment using uv if available. To set up manually with Python 3.13 from PowerShell, run these commands in the project folder.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe app.py --open
```

1. Select a sample, upload a single de-identified T1 brain MRI slice, or drop it into the viewer. Review the preview and click **Analyze** under Model results. The app waits for this click before sending the image to the local models. JPG and PNG are supported up to 8 MB and 12 megapixels. DICOM, NIfTI and multi-frame images are outside the supported format.
2. Switch between **CNN** and **DCN**. Compare the original with the amber overlay. The location describes the mask centroid in the displayed image, independent of anatomical orientation. Area is the share of all pixels in this 2D frame, including background. It does not measure tumor volume.
3. Open **Training reference** to inspect a different, labeled training image. Each model selects the closest normalized feature vector by cosine similarity among 64 reference images in its predicted class. The amber mark on the reference comes from the dataset mask.
4. **Model comparison** shows both overlays for the current image, aggregate bar charts, training curves, per-class results and confusion matrices. Class agreement only compares the top labels. Both models can be wrong or draw different regions.
5. **Recent searches** lists the last five successfully analyzed uploads in this tab, newest first. Samples and previews are excluded. Choose **View results** to restore a scan or **Compare** to see its two overlays and scores without running inference again. The test charts describe the screened dataset. **Clear scan** leaves the list intact. **Clear history** removes the list and any displayed result from it. Refreshing or closing the tab clears the history.

Uploads are handled in memory. The app binds to loopback only, does not save scans or send them to external services, and requests no browser caching. The server is designed for one local user. Do not expose it to a network.

## Training and evaluation

Data comes from [BRISC 2025 on Kaggle](https://www.kaggle.com/datasets/briscdataset/brisc2025) by Fateh et al. See [BRISC dataset paper](https://doi.org/10.1038/s41597-026-06753-y) and the [authors' preprint](https://arxiv.org/abs/2506.14318). The bundled sample PNGs are grayscale versions of test images. The gallery contains downsampled training images, binary reference masks, source IDs and feature vectors. Check the dataset terms before redistribution. The original archive and training caches stay in the ignored data directory.

For a clean reproduction, use Python 3.13, install requirements-train.txt and place the downloaded archive at `data/brisc.zip`. The original build used PyTorch 2.7.1 with CUDA 12.6. CPU training also works but takes longer. The commands below replace the current model files. Keep a backup before retraining.

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.venv\Scripts\python.exe prepare.py
.venv\Scripts\python.exe train.py
.venv\Scripts\python.exe evaluate.py
.venv\Scripts\python.exe -m unittest -v
```

For a uv-created environment use `uv pip install -r requirements-train.txt` for the installation step. Restart the app after evaluation. Training checkpoints are in data. The web app only needs the exported ONNX files, metrics.json, gallery.npz and static resources.

If training stops, resume the interrupted network with `.venv\Scripts\python.exe train.py --model DCN --resume` or substitute CNN. Use the original batch size and epoch count. New checkpoints include model, optimizer, schedule and training history. Run evaluation again after both exports finish.

### Method

- The loader uses the provided train and test folders, processing train first. It removes repeated 128 × 128 grayscale input arrays within and across the splits. It pairs annotations by image ID and assigns empty masks to no-tumor examples.
- A shared encoder feeds two heads. Global average pooling and a linear classifier predict glioma, meningioma, pituitary tumor or no tumor. The decoder uses skip connections and predicts a binary mask. CNN uses one convolution per block. DCN uses two convolutions per block and wider feature maps.
- Both models use the same normalized inputs, geometric augmentation on paired images and masks, intensity jitter, AdamW and a one-cycle learning rate schedule. The loss combines classification cross entropy, binary cross entropy and soft Dice loss. The fixed final epoch is exported. RNG seeds are set, but GPU runs can vary.
- Both networks ran for 25 epochs with a batch size of 64. The supplied DCN resumed after epoch 15 from saved weights with the learning-rate schedule advanced to the same point. The original checkpoint lacked AdamW state, so its optimizer moments restarted. This affects direct comparisons and exact reproduction. The curves use per-epoch training scores. The combination of segmentation and classification losses means that the loss is not a percentage.
- Evaluation uses ONNX Runtime, argmax for classification and a fixed 0.5 sigmoid cutoff for segmentation. A no-tumor prediction does not hide a positive mask. Precision, recall and F1 are unweighted means across the four classes. Dice and IoU are averaged per tumor-labeled slice. The empty-mask rate is reported separately on no-tumor images. See [measured results](models/metrics.json).
- The four examples are axial slices from the screened test set chosen by median annotated area within class, independently of predictions. The glioma sample demonstrates a disagreement between CNN and DCN.

### Verify the results

The original evaluation contained near-duplicates of training images. The older scores of 95.41% and 98.77% over 894 slices are superseded. The revised evaluation keeps the original fitted models and screens the test inputs before computing any scores. The filter was developed after seeing the initial results. It does not establish patient independence.

`split_audit.py` compares 128 × 128 grayscale arrays using Pearson correlation in the original and horizontally flipped orientations. A correlation of at least 0.99 flags a possible duplicate. The supplied data had 460 mirrored matches and 2 direct matches with training images. Within the remaining test set, 35 redundant images were dropped in dataset order and both members of one conflicting pair were excluded. The 395 retained slices include 176 gliomas, 25 meningiomas, 57 pituitary tumors and 137 no-tumor examples. The small meningioma count makes that class particularly sensitive to individual errors.

| Model | Correct | Accuracy | Macro F1 | Mean Dice | Mean IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN | 369 / 395 | 93.42% | 86.60% | 63.50% | 52.72% |
| DCN | 385 / 395 | 97.47% | 94.14% | 67.04% | 56.47% |

With the local app running, the original BRISC archive and both prepared datasets present, run `.venv\Scripts\python.exe verify.py`. The audit sends only the dataset test JPEGs to the loopback server. It verifies dataset labels and mask inputs, model outputs, mask areas, locations, selected training references, class metrics, paired outcomes and overlap scores. It writes `reports/cases.csv` with one row per original test input. Filter the status column to `included` to reproduce the new comparison. Scores, areas, Dice, IoU and correlation use fractions. For no-tumor images, Dice and IoU are blank. Use `--port` to check a different local port.

### Limits

The model cannot check that an upload is an MRI or detect unfamiliar scanners, sequences or conditions. Class scores are uncalibrated. Masks may miss lesions or include normal structures. Resizing can erase small details. The test split is image-based and no independent patient-level separation was verified. There is no external validation. Metrics describe this dataset only.

## Backup

The portable ZIP contains the source, tests, fitted ONNX models, metrics, gallery and samples. It omits Python environments, cached packages, training checkpoints and the full public dataset. Keep a copy on another drive. No GitHub repository is required. Run `python backup.py` to refresh the ZIP after updating the project.
