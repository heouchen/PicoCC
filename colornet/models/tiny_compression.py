import copy

import torch


def compress_duplicate_edge(model):
    if model.histogram_channels not in (4, 5):
        raise ValueError("Expected native TinyUNet histogram channels")
    result = copy.deepcopy(model)
    first = result.encoder.encoders[0][0].double_conv_1.conv
    if (
        first.in_channels != model.histogram_channels + 4
        or first.weight.shape[1] != first.in_channels
    ):
        raise ValueError("Expected image histograms, UV and two fingerprint inputs")
    weight = first.weight.detach()
    merged = torch.cat([weight[:, :1], weight[:, 1:2] + weight[:, 2:3], weight[:, 3:]], dim=1)
    first.weight = torch.nn.Parameter(merged, requires_grad=first.weight.requires_grad)
    first.in_channels -= 1
    result.histogram_channels -= 1
    result._duplicate_edge_compressed = True
    result._experiment_input_ablation = "duplicate_edge_compressed"
    return result


def compressed_inputs(inputs, *, verify_duplicate=False):
    histogram, features = inputs["histogram"], inputs["model_histogram"]
    if histogram.shape[1] not in (4, 5) or features.shape[2] != histogram.shape[1] + 4:
        raise ValueError("Expected the native TinyUNet histogram input contract")
    if verify_duplicate and (
        not torch.equal(histogram[:, 1], histogram[:, 2])
        or not torch.equal(features[:, :, 1], features[:, :, 2])
    ):
        raise ValueError("The first-order edge channels are not identical")
    result = {
        **inputs,
        "histogram": torch.cat((histogram[:, :2], histogram[:, 3:]), dim=1),
        "model_histogram": torch.cat((features[:, :, :2], features[:, :, 3:]), dim=2),
    }
    if "region_features" in inputs:
        regions = inputs["region_features"]
        if verify_duplicate and not torch.equal(regions[:, :, 1], regions[:, :, 2]):
            raise ValueError("Regional edge channels are not duplicates")
        result["region_features"] = torch.cat((regions[:, :, :2], regions[:, :, 3:]), dim=2)
    return result
