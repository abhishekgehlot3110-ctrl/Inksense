# InkSense

**Every Stroke Tells a Story.**

InkSense is a handwritten character recognition web app. Draw or upload a character, and a Convolutional Neural Network (CNN) predicts it in your browser.

Developed by **Abhishek** as an academic project.

## Features

- Drawing canvas with mouse and touch support, undo, redo and clear
- PNG and JPG image upload
- Recognition of 62 classes: 0–9, A–Z and a–z
- Confidence score and alternative predictions
- Session history, sample characters and dark/light mode
- Runs locally: your drawings are not sent to any server

## Technology

- HTML, CSS and JavaScript
- TensorFlow.js for recognition in the browser
- Python and NumPy for training the CNN
- Pillow for image preprocessing during training
- MNIST and EMNIST (byclass) datasets

## Model

Input (28×28) → Conv (32) → ReLU → Pooling → Conv (64) → ReLU → Pooling → Flatten → Dense (256) → Softmax (62)

## How to run

You need Python 3 and an internet connection (the page loads TensorFlow.js online).

```
python -m http.server 8000
```

Open http://localhost:8000. The trained model is read from `model/weights.bin`.

## How to train again (Windows)

1. Download [EMNIST](https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip) and save it as `data/emnist.zip`.
2. Rename or remove `model/weights.bin`.
3. Run `.\run.bat`.

## Limitations

- Look-alike characters (0/O, 1/l/I, k/K) can be confused.
- Cursive or looped writing may be read wrongly.
- Recognizes one character at a time.
