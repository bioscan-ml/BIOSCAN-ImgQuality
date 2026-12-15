"""Zero-shot image and prompt encoding for CLIP."""

import clip
import torch

from .prompts import TEMPLATES


def load_clip(model_name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load(model_name, device=device)
    return model.eval(), preprocess, device


def text_embedding(model, texts, device):
    with torch.inference_mode():
        tokens = clip.tokenize(texts).to(device)
        features = model.encode_text(tokens).float()
        features /= features.norm(dim=-1, keepdim=True)
        return features


def mean_text_feature(features):
    feature = features if features.ndim == 1 else features.mean(dim=0)
    return feature / feature.norm()


def binary_probability(image_features, positive_features, negative_features):
    pair_features = torch.stack([positive_features, negative_features])
    logits = 100 * image_features @ pair_features.T
    return logits.softmax(dim=1)[:, 0]


def multi_view_probability(image_features, positive_features, negative_features):
    probabilities = [
        binary_probability(features, positive_features, negative_features)
        for features in image_features
    ]
    return torch.stack(probabilities).mean(dim=0)


def encode_prompts(model, prompts, device):
    return torch.stack([
        mean_text_feature(text_embedding(
            model, [template.format(prompt) for template in TEMPLATES], device
        ))
        for prompt in prompts
    ])


def encode_views(model, original, cropped, image_view, device):
    views = {"original": (original,), "cropped": (cropped,), "both": (original, cropped)}
    features = []
    for images in views[image_view]:
        encoded = model.encode_image(images.to(device, non_blocking=True)).float()
        features.append(encoded / encoded.norm(dim=-1, keepdim=True))
    return features


def score_prompts(image_features, prompt_features):
    """Measure each prompt's influence by omitting it from the ensemble."""
    means = {role: mean_text_feature(features) for role, features in prompt_features.items()}
    probs = multi_view_probability(image_features, means["positive"], means["negative"])
    influences = {}
    for role, features in prompt_features.items():
        total = features.sum(dim=0)
        for i, feature in enumerate(features):
            reduced = means.copy()
            if len(features) > 1:
                reduced[role] = mean_text_feature((total - feature) / (len(features) - 1))
            without = multi_view_probability(image_features, reduced["positive"], reduced["negative"])
            influences[f"{role}_{i}"] = (probs - without).cpu().tolist()
    return probs.cpu().tolist(), influences
