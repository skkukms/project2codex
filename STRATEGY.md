# Project 2 SR Strategy

## Goal

Preserve the provided 256 GAN's face structure and train a small 256-to-1024
super-resolution refiner using only the provided FFHQ train split.

## Model

```text
z(512) -> frozen baseline G -> 256 RGB -> SR refiner -> 1024 RGB
```

The refiner predicts small RGB residuals at 512 and 1024. Both RGB heads are
zero initialized, so training starts from the exact two-stage bilinear-upsampled
baseline.

- Frozen baseline G: about 21.196M parameters
- Trainable SR refiner: about 0.802M parameters
- Composed submission G: about 21.997M parameters
- Assignment limit: under 40M parameters

## Experiments

1. Export the original baseline ONNX and record its validation FID.
2. Train `configs/refiner_1024_supervised_colab.yaml`.
3. Compare supervised checkpoints by validation FID and fixed sample grid.
4. Only if the supervised result is stable, initialize
   `configs/refiner_1024_adversarial_colab.yaml` from the best supervised
   checkpoint.
5. Keep the adversarial checkpoint only when it improves FID without visible
   sharpening artifacts.

Do not use validation or test images for training.
