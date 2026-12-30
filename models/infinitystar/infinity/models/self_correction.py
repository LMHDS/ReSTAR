# Copyright (c) 2025 FoundationVision
# SPDX-License-Identifier: MIT

import numpy as np
import torch


class SelfCorrection(object):
    def __init__(self, vae, args):
        self.noise_apply_layers = args.noise_apply_layers
        self.noise_apply_requant = args.noise_apply_requant
        self.noise_apply_strength = args.noise_apply_strength
        if not isinstance(self.noise_apply_strength, list):
            self.noise_apply_strength = str(self.noise_apply_strength)
            self.noise_apply_strength = list(map(float, self.noise_apply_strength.split(',')))
        if len(self.noise_apply_strength) == 1:
            self.noise_apply_strength = self.noise_apply_strength[0]
        self.apply_spatial_patchify = args.apply_spatial_patchify
        self.vae = vae
        print(f'self.noise_apply_strength: {self.noise_apply_strength}')

    def apply_noise_requant(self, bit_indices, quantized, args, device, si, lfq=None, noise_apply_strength=None):
        if lfq is None:
            lfq = self.vae.quantizer.lfq
        if noise_apply_strength is None:
            noise_apply_strength = self.noise_apply_strength
        if isinstance(noise_apply_strength, list):
            noise_apply_strength = np.random.randint(0, max(1, 100 * noise_apply_strength[si]+1)) * 0.01
        else:
            noise_apply_strength = np.random.randint(0, max(1, 100 * noise_apply_strength+1)) * 0.01
        mask = torch.rand(*bit_indices.shape, device=device) < noise_apply_strength
        pred_bit_indices = bit_indices.clone()
        if args.num_of_label_value == 2:
            pred_bit_indices[mask] = 1 - pred_bit_indices[mask]
        else:
            noise = torch.randint(0, args.num_of_label_value, bit_indices.shape, dtype=bit_indices.dtype, device=device)
            pred_bit_indices[mask] = noise[mask]
        if self.noise_apply_requant:
            quantized = lfq.indices_to_codes(pred_bit_indices, label_type = 'bit_label')
        return pred_bit_indices, quantized
