"""Random changes applied to training batches only.

Both functions expect standardized inputs and return a new tensor, so the stored windows never change.
Spectrograms are never flipped or rotated: the vertical axis is frequency, and a flip would move a fault
signature to a frequency where it cannot occur.
"""

import torch

# 512 samples is longer than one shaft revolution (about 400 to 416 samples at 12 kHz),
# so a shifted window can start at any shaft angle.
MAX_SHIFT = 512
# Noise is scaled by each window's own standard deviation. All classes then get the same
# signal-to-noise ratio (about 26 dB), and the noise level cannot become a clue to the class.
NOISE_LEVEL = 0.05
# The spectrogram has 129 frequency bins and only 15 time frames, so the time mask stays very small.
MAX_FREQUENCY_BINS = 12
MAX_TIME_FRAMES = 2


def augment_waveforms(batch, generator):
    """Shift each (1, 2048) window in time and add weak Gaussian noise."""
    count, _, length = batch.shape
    shifts = torch.randint(-MAX_SHIFT, MAX_SHIFT + 1, (count, 1), generator=generator)
    # The shift is circular: samples pushed out on one side return on the other, so the length stays 2,048.
    positions = (torch.arange(length) - shifts) % length
    shifted = batch.gather(2, positions.unsqueeze(1))
    noise = torch.randn(batch.shape, generator=generator)
    return shifted + NOISE_LEVEL * batch.std(dim=2, keepdim=True) * noise


def random_mask(count, size, max_width, generator):
    """Mark one random block of 0 to max_width neighbouring positions per sample."""
    widths = torch.randint(0, max_width + 1, (count, 1), generator=generator)
    # Draw a start that always leaves room for the whole block.
    starts = (torch.rand((count, 1), generator=generator) * (size - widths + 1)).long()
    positions = torch.arange(size)
    return (positions >= starts) & (positions < starts + widths)


def augment_spectrograms(batch, generator):
    """Hide one band of frequencies and one short block of time in each (1, 129, 15) spectrogram."""
    count, _, bins, frames = batch.shape
    frequency = random_mask(count, bins, MAX_FREQUENCY_BINS, generator).view(count, 1, bins, 1)
    time = random_mask(count, frames, MAX_TIME_FRAMES, generator).view(count, 1, 1, frames)
    # Inputs are standardized, so 0 is the training mean.
    return batch.masked_fill(frequency | time, 0.0)
