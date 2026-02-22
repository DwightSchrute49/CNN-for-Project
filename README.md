# Cats vs Dogs Classifier using CNN and TensorFlow (Docker)

This project trains a CNN model to classify cats and dogs using TensorFlow and Docker.

## Features

- Data augmentation
- Docker-based training
- CNN model
- Image prediction support

## Tech stack

- TensorFlow
- Docker
- Python

## How to run

Train:
docker run -it --rm -v ${PWD}:/app -w /app tensorflow/tensorflow:latest python train.py

Test:
docker run -it --rm -v ${PWD}:/app -w /app tensorflow/tensorflow:latest python test.py
