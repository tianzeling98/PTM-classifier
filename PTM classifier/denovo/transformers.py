"""Transformer models"""
import re
import os
import logging
import torch

from depthcharge.components.encoders import MassEncoder, PeakEncoder, PositionalEncoder
from depthcharge.masses import PeptideMass
from depthcharge import utils

logger = logging.getLogger("ptmclassifier")

class SmileEncoder(torch.nn.Module):
    """Encode mass spectrum by discretizing m/z and intensity values into embeddings.

    This encoder converts continuous m/z and intensity values into discrete integers.
    It splits the m/z value into its integer and fractional parts 
    and scales the intensity by 1000. 
    These three discrete components are then embedded separately using learned embedding dictionaries and concatenated 
    before being projected to the desired output dimensionality.

    Parameters
    ----------
    dim_model : int
        The latent dimensionality (number of features) to represent each peak 
        in the mass spectrum.
    """

    def __init__(
        self,
        dim_model,
    ):
        """Initialize the SmileEncoder.
        
        Parameters
        ----------
        dim_model : int
            The dimensionality of the output features.
        """

        super().__init__()
        self.dim_model = dim_model
        
        # Embedding dictionary for the integer part of m/z (expects values 0-2500)
        self.mz_embedding_int = torch.nn.Embedding(
            2500 + 1, 
            dim_model,
            padding_idx=0,
        )
        
        # Embedding dictionary for the fractional part of m/z (scaled by 1000, expects 0-999)
        self.mz_embedding_float = torch.nn.Embedding(
            1000, 
            dim_model,
            padding_idx=0,
        )
        
        # Embedding dictionary for the intensity (scaled by 1000, expects 0-1000)
        self.intensity_embedding = torch.nn.Embedding(
            1000 + 1, 
            dim_model,
            padding_idx=0,
        )
        self.fc = torch.nn.Linear(dim_model * 3, dim_model)

    def forward(self, X):
        """Encode m/z values and intensities into latent representations.

        Note that we expect intensities to fall within the interval [0, 1], 
        and m/z values to fall within the interval [0, 2500].

        Parameters
        ----------
        X : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra to embed. Axis 0 represents a mass spectrum, axis 1
            contains the peaks in the mass spectrum, and axis 2 is essentially
            a 2-tuple specifying the m/z-intensity pair for each peak. These
            should be zero-padded, such that all of the spectra in the batch
            are the same length.

        Returns
        -------
        out : torch.Tensor of shape (n_spectra, n_peaks, dim_model)
            The encoded features for the mass spectra.
        """
        # Extract m/z and scale intensity
        mz = X[:, :, 0]
        intensity = torch.floor(X[:, :, 1] * 1000).long()
        
        # Split m/z into integer and scaled fractional parts
        mz_int = torch.floor(mz).long()
        mz_float = torch.floor((mz - mz_int) * 1000).long()
        
        # Look up embeddings and concatenate them along the last dimension
        total = torch.cat([self.mz_embedding_int(mz_int), 
                           self.mz_embedding_float(mz_float), 
                           self.intensity_embedding(intensity)], dim=-1)
                           
        # Project the concatenated embeddings back to the original dim_model
        out = self.fc(total)
        return out

    
class SpectrumEncoder(torch.nn.Module):
    """A Transformer encoder for input mass spectra.

    Parameters
    ----------
    dim_model : int, optional
        The latent dimensionality to represent peaks in the mass spectrum.
    n_head : int, optional
        The number of attention heads in each layer. ``dim_model`` must be
        divisible by ``n_head``.
    dim_feedforward : int, optional
        The dimensionality of the fully connected layers in the Transformer
        layers of the model.
    n_layers : int, optional
        The number of Transformer layers.
    dropout : float, optional
        The dropout probability for all layers.
    peak_encoder : bool, optional
        Use positional encodings m/z values of each peak.
    dim_intensity: int or None, optional
        The number of features to use for encoding peak intensity.
        The remaining (``dim_model - dim_intensity``) are reserved for
        encoding the m/z value.
    """

    def __init__(
            self,
            dim_model=128,
            n_head=8,
            dim_feedforward=1024,
            n_layers=1,
            dropout=0,
            dim_intensity=None,
            encoder_type=0,
    ):
        """Initialize a SpectrumEncoder"""
        super().__init__()

        self.latent_spectrum = torch.nn.Parameter(torch.randn(1, 1, dim_model))

        if encoder_type == 0:
            #Original sin/cos encoder
            self.peak_encoder = PeakEncoder(
                dim_model,
                dim_intensity=dim_intensity,
            )
        elif encoder_type == 1:
            #separate mz，intensity to integers
            self.peak_encoder = SmileEncoder(dim_model)
        
        #====Some bugs for encoing strategies below=====
        elif encoder_type == 2:
            #separate mz，intensity to integers, encode intensity use a linear layer
            self.peak_encoder = SmileEncoder_new(dim_model)
        elif encoder_type == 3:
            #integrate encoder1+encoder2
            self.peak_encoder = BothEncoder(dim_model,
                dim_intensity=dim_intensity)
        else:
            # SmileEncoder + PeakEncoder
            self.peak_encoder = BothEncoder2(dim_model,
                dim_intensity=dim_intensity)
        # The Transformer layers:
        layer = torch.nn.TransformerEncoderLayer(
            d_model=dim_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=dropout,
        )

        self.transformer_encoder = torch.nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
        )

    def forward(self, spectra):
        """The forward pass.

        Parameters
        ----------
        spectra : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra to embed. Axis 0 represents a mass spectrum, axis 1
            contains the peaks in the mass spectrum, and axis 2 is essentially
            a 2-tuple specifying the m/z-intensity pair for each peak. These
            should be zero-padded, such that all of the spectra in the batch
            are the same length.

        Returns
        -------
        latent : torch.Tensor of shape (n_spectra, n_peaks + 1, dim_model)
            The latent representations for the spectrum and each of its
            peaks.
        mem_mask : torch.Tensor
            The memory mask specifying which elements were padding in X.
        """
        zeros = ~spectra.sum(dim=2).bool()
        mask = [
            torch.tensor([[False]] * spectra.shape[0]).type_as(zeros),
            zeros,
        ]
        mask = torch.cat(mask, dim=1)
        peaks = self.peak_encoder(spectra)

        # Add the spectrum representation to each input:
        latent_spectra = self.latent_spectrum.expand(peaks.shape[0], -1, -1)

        peaks = torch.cat([latent_spectra, peaks], dim=1)
        return self.transformer_encoder(peaks, src_key_padding_mask=mask), mask

    @property
    def device(self):
        """The current device for the model"""
        return next(self.parameters()).device


# class SmileEncoder_new(torch.nn.Module):
#     """Encode mass spectrum.

#     Parameters
#     ----------
#     dim_model : int
#         The number of features to output.
#     dim_intensity : int, optional
#         The number of features to use for intensity. The remaining features
#         will be used to encode the m/z values.
#     min_wavelength : float, optional
#         The minimum wavelength to use.
#     max_wavelength : float, optional
#         The maximum wavelength to use.
#     learned_intensity_encoding : bool, optional
#         Use a learned intensity encoding as opposed to a sinusoidal encoding.
#         Note that for the sinusoidal encoding, this encoder expects values
#         between [0, 1].
#     """

#     def __init__(
#             self,
#             dim_model,
#     ):
#         """Initialize the MzEncoder"""
#         super().__init__()
#         self.dim_model = dim_model
#         self.mz_embedding_int = torch.nn.Embedding(
#             2500 + 1,
#             dim_model,
#             padding_idx=0,
#         )
#         self.mz_embedding_float = torch.nn.Embedding(
#             1000,
#             dim_model,
#             padding_idx=0,
#         )
#         self.intensity_embedding = torch.nn.Linear(1, self.dim_model, bias=False)
#         self.fc = torch.nn.Linear(dim_model * 3, dim_model)

#     def forward(self, X):
#         """Encode m/z values and intensities.

#         Note that we expect intensities to fall within the interval [0, 1].

#         Parameters
#         ----------
#         X : torch.Tensor of shape (n_spectra, n_peaks, 2)
#             The spectra to embed. Axis 0 represents a mass spectrum, axis 1
#             contains the peaks in the mass spectrum, and axis 2 is essentially
#             a 2-tuple specifying the m/z-intensity pair for each peak. These
#             should be zero-padded, such that all of the spectra in the batch
#             are the same length.

#         Returns
#         -------
#         torch.Tensor of shape (n_spectra, n_peaks, dim_model)
#             The encoded features for the mass spectra.
#         """
#         mz = X[:, :, 0]
#         intensity = X[:, :, [1]]
#         mz_int = torch.floor(mz).long()
#         mz_float = torch.floor((mz - mz_int) * 1000).long()
#         total = torch.cat(
#             [self.mz_embedding_int(mz_int), self.mz_embedding_float(mz_float), self.intensity_embedding(intensity)],
#             dim=-1)
#         out = self.fc(total)
#         return out



# class BothEncoder(torch.nn.Module):
#     """
#     Encode mass spectrum.
    
#     Parameters
#     ----------
#     dim_model : int
#         The number of features to output.
#     dim_intensity : int, optional
#         The number of features to use for intensity. The remaining features
#         will be used to encode the m/z values.
#     min_wavelength : float, optional
#         The minimum wavelength to use.
#     max_wavelength : float, optional
#         The maximum wavelength to use.
#     learned_intensity_encoding : bool, optional
#         Use a learned intensity encoding as opposed to a sinusoidal encoding.
#         Note that for the sinusoidal encoding, this encoder expects values
#         between [0, 1].
#     """

#     def __init__(
#         self,
#         dim_model,
#         dim_intensity,
#     ):
#         """Initialize the MzEncoder"""
#         super().__init__()
#         self.peak = PeakEncoder(
#                 dim_model,
#                 dim_intensity=dim_intensity,)
#         self.smile = SmileEncoder(dim_model)
#         self.fc = torch.nn.Linear(dim_model * 2, dim_model)

#     def forward(self, X):
#         """Encode m/z values and intensities.

#         Note that we expect intensities to fall within the interval [0, 1].

#         Parameters
#         ----------
#         X : torch.Tensor of shape (n_spectra, n_peaks, 2)
#             The spectra to embed. Axis 0 represents a mass spectrum, axis 1
#             contains the peaks in the mass spectrum, and axis 2 is essentially
#             a 2-tuple specifying the m/z-intensity pair for each peak. These
#             should be zero-padded, such that all of the spectra in the batch
#             are the same length.

#         Returns
#         -------
#         torch.Tensor of shape (n_spectra, n_peaks, dim_model)
#             The encoded features for the mass spectra.
#         """
#         total = torch.cat([self.peak(X), self.smile(X)], dim=-1)
#         out = self.fc(total)
#         return out

# class BothEncoder2(torch.nn.Module):
#     """Encode mass spectrum.

#     Parameters
#     ----------
#     dim_model : int
#         The number of features to output.
#     dim_intensity : int, optional
#         The number of features to use for intensity. The remaining features
#         will be used to encode the m/z values.
#     min_wavelength : float, optional
#         The minimum wavelength to use.
#     max_wavelength : float, optional
#         The maximum wavelength to use.
#     learned_intensity_encoding : bool, optional
#         Use a learned intensity encoding as opposed to a sinusoidal encoding.
#         Note that for the sinusoidal encoding, this encoder expects values
#         between [0, 1].
#     """

#     def __init__(
#         self,
#         dim_model,
#         dim_intensity,
#     ):
#         """Initialize the MzEncoder"""
#         super().__init__()
#         self.peak = PeakEncoder(
#                 dim_model,
#                 dim_intensity=dim_intensity,)
#         self.smile = SmileEncoder_new(dim_model)
#         self.fc = torch.nn.Linear(dim_model * 2, dim_model)

#     def forward(self, X):
#         """Encode m/z values and intensities.

#         Note that we expect intensities to fall within the interval [0, 1].

#         Parameters
#         ----------
#         X : torch.Tensor of shape (n_spectra, n_peaks, 2)
#             The spectra to embed. Axis 0 represents a mass spectrum, axis 1
#             contains the peaks in the mass spectrum, and axis 2 is essentially
#             a 2-tuple specifying the m/z-intensity pair for each peak. These
#             should be zero-padded, such that all of the spectra in the batch
#             are the same length.

#         Returns
#         -------
#         torch.Tensor of shape (n_spectra, n_peaks, dim_model)
#             The encoded features for the mass spectra.
#         """
#         total = torch.cat([self.peak(X), self.smile(X)], dim=-1)
#         out = self.fc(total)
#         return out



# def generate_tgt_mask(sz):
#     """Generate a square mask for the sequence. The masked positions
#     are filled with float('-inf'). Unmasked positions are filled with
#     float(0.0).

#     This function is a slight modification of the version in the PyTorch
#     repository.

#     Parameters
#     ----------
#     sz : int
#         The length of the target sequence.
#     """
#     mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
#     mask = (
#         mask.float()
#             .masked_fill(mask == 0, float("-inf"))
#             .masked_fill(mask == 1, float(0.0))
#     )
#     return mask