# CNN Assignment 1

This project explores convolutional neural networks and transfer learning on
CIFAR-10. The work is implemented in the
[`CNN_A1_Shorouk_Anas_Omnia_Noura.ipynb`](CNN_A1_Shorouk_Anas_Omnia_Noura.ipynb)
Jupyter notebook.

## Project work

The notebook covers:

1. **Data pipeline** — downloads CIFAR-10, samples a balanced training subset,
   resizes and normalizes images, and prepares PyTorch data loaders.
2. **CNN architectures** — implements ResNet-18 and AlexNet from scratch and
   checks their outputs and parameter counts against torchvision models.
3. **Training framework** — trains and evaluates models, recording accuracy,
   loss, trainable parameter counts, and timing.
4. **ResNet-18 transfer learning** — compares training from scratch with
   pretrained models using different fine-tuning depths.
5. **AlexNet transfer learning** — compares scratch training and pretrained
   fine-tuning configurations.
6. **Reduced-data experiment** — repeats selected ResNet-18 experiments with
   fewer training examples per class.

The full assignment brief and the Task 7 report are included as
[`CNN_Assignment1.pdf`](CNN_Assignment1.pdf) and
[`Task7_Report.pdf`](Task7_Report.pdf).

## Dataset and experiment settings

- **Dataset:** [CIFAR-10](https://huggingface.co/datasets/uoft-cs/cifar10),
  loaded using Hugging Face Datasets.
- **Classes:** 10.
- **Image size:** 64 × 64 pixels.
- **Training subset:** 500 images per class (5,000 total).
- **Test subset:** first 2,000 test examples.
- **Reduced training subset:** 50 images per class (500 total).
- **Training:** 10 epochs, batch size 64; the notebook selects CUDA when
  available and otherwise uses CPU.

The notebook also loads ImageNet-pretrained ResNet-18 and AlexNet weights for
transfer-learning experiments.

## Requirements

Use Python with Jupyter Notebook or JupyterLab. Install the libraries used by
the notebook:

```bash
python -m pip install numpy pandas matplotlib torch torchvision datasets
```

A CUDA-enabled PyTorch installation and GPU are optional, but recommended for
faster training. An internet connection is needed to download CIFAR-10 and
pretrained model weights.

## Run

1. Clone or download this project.
2. Install the requirements above.
3. Open `CNN_A1_Shorouk_Anas_Omnia_Noura.ipynb` in Jupyter.
4. Run the cells in order.

The notebook uses a fixed random seed (`42`) for repeatable data sampling and
training initialization. It saves experiment results as pickle files in the
working directory.
