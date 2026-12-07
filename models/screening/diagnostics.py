"""Inspect a model using the actual named forward inputs."""
import torch


def diagnose_model(model, inputs):
    modes = {module: module.training for module in model.modules()}
    try:
        model.eval()
        with torch.no_grad():
            prediction = model(**inputs)
    finally:
        for module, training in modes.items():
            module.training = training
    return {
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()
                                    if parameter.requires_grad),
        "input_shapes": {name: list(tensor.shape) for name, tensor in inputs.items()},
        "output_shape": list(prediction.shape),
        "predictions_finite": bool(torch.isfinite(prediction).all()),
    }
