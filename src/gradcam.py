import cv2
import numpy as np
import torch
import torch.nn.functional as F

class GradCAM:
    """Gradient-weighted Class Activation Mapping (Grad-CAM) for Explainable AI."""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_heatmap(self, input_tensor, class_idx=None):
        self.model.eval()
        output = self.model(input_tensor)
        probs = F.softmax(output, dim=1)

        if class_idx is None:
            class_idx = torch.argmax(probs, dim=1).item()

        confidence = probs[0, class_idx].item()

        self.model.zero_grad()
        target = output[0, class_idx]
        target.backward()

        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze().cpu().numpy()

        cam = np.maximum(cam, 0)
        if np.max(cam) != 0:
            cam = cam / np.max(cam)

        return cam, class_idx, confidence, probs.detach().cpu().numpy()[0]

def overlay_heatmap(original_img_rgb, heatmap, alpha=0.45):
    """Overlays JET colormap heatmap onto original RGB image."""
    h, w, _ = original_img_rgb.shape
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)
    superimposed = cv2.addWeighted(original_img_rgb, 1 - alpha, colored_heatmap, alpha, 0)
    return superimposed, colored_heatmap
