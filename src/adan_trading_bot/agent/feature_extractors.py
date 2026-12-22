"""Feature extractors for the ADAN trading agent.

This module contains custom feature extractors for processing market data
in the form of images and vectors for use with reinforcement learning agents.
"""

"""Feature extractors for the ADAN trading agent.

This module contains custom feature extractors for processing market data
in the form of images and vectors for use with reinforcement learning agents.
"""

# Standard library imports
from typing import Dict, List, Optional, Any

# Third-party imports
import gymnasium as gym
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# Local application imports
from adan_trading_bot.common.utils import get_logger

# Set up logging
logger = get_logger(__name__)

# Define type hints for better code readability
Tensor = th.Tensor

class ChannelAttention(nn.Module):
    """Channel Attention Module.

    This module implements channel attention mechanism which learns to focus on
    important channels in the input feature maps.

    Args:
        num_channels: Number of input channels
        reduction_ratio: Reduction ratio for the bottleneck layer.
            Defaults to 16.
    """

    def __init__(self, num_channels: int, reduction_ratio: int = 16) -> None:
        """Initialize the ChannelAttention module.

        Args:
            num_channels: Number of input channels
            reduction_ratio: Reduction ratio for the bottleneck layer
        """
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # Shared MLP with bottleneck
        hidden_channels = max(num_channels // reduction_ratio, 4)
        self.mlp = nn.Sequential(
            nn.Linear(num_channels, hidden_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, num_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass for channel attention.

        Args:
            x: Input feature map of shape (batch_size, channels, height, width)

        Returns:
            Output feature map with channel attention applied
        """
        # Average and max pooling along spatial dimensions
        avg_out = self.mlp(self.avg_pool(x).view(x.size(0), -1))
        max_out = self.mlp(self.max_pool(x).view(x.size(0), -1))

        # Combine and apply sigmoid
        channel_weights = self.sigmoid(avg_out + max_out)

        # Apply attention weights to input
        return x * channel_weights.view(x.size(0), x.size(1), 1, 1)

class TemporalAttention(nn.Module):
    """Temporal Attention module for sequence data.

    Applies multi-head self-attention along the temporal dimension to capture
    long-range dependencies in sequential data.

    Args:
        num_features: Number of input features
        num_heads: Number of attention heads (default: 4)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(self, num_features: int, num_heads: int = 4,
                 dropout: float = 0.1) -> None:
        """Initialize the Temporal Attention module.

        Args:
            num_features: Number of input features
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()

        if num_features % num_heads != 0:
            raise ValueError(
                f"Number of features ({num_features}) must be divisible by "
                f"number of heads ({num_heads})")

        self.num_heads = num_heads
        self.head_dim = num_features // num_heads
        self.scale = self.head_dim ** -0.5

        # Projections for query, key, value
        self.query = nn.Linear(num_features, num_features)
        self.key = nn.Linear(num_features, num_features)
        self.value = nn.Linear(num_features, num_features)

        # Output projection
        self.out_proj = nn.Linear(num_features, num_features)

        # Dropout and layer norm
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(num_features)

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """Forward pass through the temporal attention module.

        Args:
            x: Input tensor of shape [batch, seq_len, features]
            mask: Optional mask tensor of shape [batch, seq_len] or
                [batch, seq_len, seq_len] where True/1 indicates positions
                that should be masked out

        Returns:
            Output tensor with temporal attention applied
        """
        batch_size, seq_len, _ = x.size()

        # Project queries, keys and values
        q = self.query(x).view(
            batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(
            batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(
            batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores
        scores = th.matmul(q, k.transpose(-2, -1)) * self.scale

        # Apply mask if provided
        if mask is not None:
            if mask.dim() == 2:  # [batch, seq_len]
                mask = mask.unsqueeze(1).unsqueeze(1)  # [batch, 1, 1, seq_len]
            elif mask.dim() == 3:  # [batch, seq_len, seq_len]
                mask = mask.unsqueeze(1)  # [batch, 1, seq_len, seq_len]

            # Apply mask (1s are masked out, 0s are kept)
            scores = scores.masked_fill(mask, float('-inf'))

        # Compute attention weights
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        output = th.matmul(attn_weights, v)

        # Reshape and project back to original dimension
        output = output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, -1)
        output = self.out_proj(output)

        # Add residual connection and layer norm
        return self.norm(x + output)

class MultiScaleFeatureExtractor(nn.Module):
    """Multi-scale feature extractor using parallel convolutions.

    Applies multiple parallel convolutional branches with different kernel sizes
    to capture features at different scales, then combines the results.

    Args:
        in_channels: Number of input channels
        out_channels_per_branch: Number of output channels per branch
        kernel_sizes: List of kernel sizes for each branch. Defaults to [3, 5, 7, 9]
    """

    def __init__(self, in_channels: int, out_channels_per_branch: int = 32,
                 kernel_sizes: Optional[List[int]] = None) -> None:
        """Initialize the multi-scale feature extractor.

        Args:
            in_channels: Number of input channels
            out_channels_per_branch: Number of output channels per branch
            kernel_sizes: List of kernel sizes for each branch
        """
        super().__init__()

        if kernel_sizes is None:
            kernel_sizes = [3, 5, 7, 9]

        self.branches = nn.ModuleList()

        for kernel_size in kernel_sizes:
            # Calculate padding to maintain spatial dimensions
            padding = (kernel_size - 1) // 2

            branch = nn.Sequential(
                nn.Conv2d(in_channels, out_channels_per_branch,
                         kernel_size=kernel_size, padding=padding, bias=False),
                nn.BatchNorm2d(out_channels_per_branch),
                nn.ReLU(inplace=True)
            )
            self.branches.append(branch)

        # Number of output channels is num_branches * out_channels_per_branch
        self.out_channels = len(kernel_sizes) * out_channels_per_branch

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through the multi-scale feature extractor.

        Args:
            x: Input tensor of shape [batch, in_channels, height, width]

        Returns:
            Concatenated output from all branches with shape
            [batch, num_branches * out_channels_per_branch, height, width]
        """
        # Process input through all branches in parallel
        branch_outputs = [branch(x) for branch in self.branches]

        # Concatenate along the channel dimension
        return th.cat(branch_outputs, dim=1)

class CustomCNNFeatureExtractor(BaseFeaturesExtractor):
    """Custom CNN feature extractor for processing market data as images.

    This feature extractor processes both image-like market data and vector
    features, applies several convolutional layers with channel and temporal
    attention, and combines the processed features with additional vector
    features for use in reinforcement learning.

    Args:
        observation_space: The observation space (must be a gym.spaces.Dict)
        features_dim: Dimension of the output features
        num_input_channels: Number of input channels in the image data
        cnn_config: Configuration dictionary for the CNN
    """

    def __init__(self,
                 observation_space: gym.spaces.Space,
                 features_dim: int = 256,
                 num_input_channels: int = 3,
                 cnn_config: Optional[Dict[str, Any]] = None) -> None:
        """Initialize the custom CNN feature extractor with channel groups and attention.

        Args:
            observation_space: The observation space (gym.spaces.Dict or gym.spaces.Box)
                For Dict: with 'image_features' and 'vector_features' keys
                For Box: treated as image_features only
            features_dim: Dimension of the output features
            num_input_channels: Number of input channels in the image data
            cnn_config: Configuration dictionary for the CNN with the following structure:
                - channel_groups: Dict defining channel groups and their processing
                - conv_layers: List of dicts for convolutional layers
                - pooling: Type of pooling ('max' or 'avg')
                - dropout: Dropout probability
                - activation: Activation function ('relu' or 'leaky_relu')
                - use_channel_attention: Whether to use channel attention
                - use_temporal_attention: Whether to use temporal attention
        """
        # Store configuration
        self.num_input_channels = num_input_channels
        self.features_dim = features_dim
        self.cnn_config = cnn_config or {
            'channel_groups': {
                'price': {'indices': [0, 1, 2], 'out_channels': 32},
                'volume': {'indices': [3], 'out_channels': 16},
                'indicators': {'indices': [4, 5, 6], 'out_channels': 32}
            },
            'conv_layers': [
                {'out_channels': 64, 'kernel_size': 3, 'stride': 1, 'padding': 1},
                {'out_channels': 128, 'kernel_size': 3, 'stride': 1, 'padding': 1},
            ],
            'pooling': 'max',
            'dropout': 0.2,
            'activation': 'leaky_relu',
            'use_channel_attention': True,
            'use_temporal_attention': True,
            'temporal_attention_heads': 4,
            'temporal_attention_dropout': 0.1
        }

        # Initialize the parent class
        super().__init__(observation_space, features_dim)

        # Build the CNN
        self.cnn = self._build_cnn(self.cnn_config)

        # Get the output dimension of the CNN
        with th.no_grad():
            # Create a dummy input to determine the output dimension - handle both Dict and Box
            if isinstance(observation_space, gym.spaces.Dict):
                # Dict observation space
                dummy_height = observation_space['image_features'].shape[-2]
                dummy_width = observation_space['image_features'].shape[-1]
            else:
                # Box observation space (C, H, W)
                dummy_height = observation_space.shape[-2]
                dummy_width = observation_space.shape[-1]

            dummy_input = th.zeros(1, num_input_channels, dummy_height, dummy_width)

            # Process through channel groups if enabled
            if hasattr(self, 'channel_groups') and self.channel_groups is not None:
                group_outputs = []
                for group_name, group in self.channel_groups.items():
                    group_indices = self.cnn_config['channel_groups'][group_name]['indices']
                    group_input = dummy_input[:, group_indices, :, :]
                    group_outputs.append(group(group_input))
                cnn_input = th.cat(group_outputs, dim=1)
            else:
                cnn_input = dummy_input

            # Process through shared CNN
            cnn_output = self.shared_cnn(cnn_input)
            self.cnn_output_dim = cnn_output.view(-1).shape[0]

        # Get the vector features dimension - handle both Dict and Box observation spaces
        if isinstance(observation_space, gym.spaces.Dict) and 'vector_features' in observation_space.spaces:
            self.vector_features_dim = observation_space['vector_features'].shape[0]
        else:
            # For Box observations, use default vector features dim
            self.vector_features_dim = 64

        # Vector features processing layer
        self.vector_fc = nn.Sequential(
            nn.Linear(self.vector_features_dim, self.vector_features_dim),
            nn.ReLU(),
            nn.Dropout(cnn_config.get('dropout', 0.2))
        )

        # Final fully connected layers
        self.combined_fc = nn.Sequential(
            nn.Linear(self.cnn_output_dim + self.vector_features_dim, 512),
            nn.ReLU(),
            nn.Dropout(cnn_config.get('dropout', 0.2)),
            nn.Linear(512, features_dim),
            nn.LayerNorm(features_dim)
        )

        # Initialize weights
        self._initialize_weights()

    def _build_channel_group(
        self,
        group_cfg: Dict[str, Any],
        global_cfg: Dict[str, Any]
    ) -> nn.Sequential:
        """Build a processing block for a channel group.

        Args:
            group_cfg: Group configuration with 'indices' and 'out_channels'
            global_cfg: Global configuration

        Returns:
            A sequential module for processing the channel group
        """
        layers = []
        in_channels = len(group_cfg['indices'])
        out_channels = group_cfg['out_channels']

        # Initial 1x1 conv to project to desired channels
        layers.extend([
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True)
        ])

        # Add channel attention if enabled
        if global_cfg.get('use_channel_attention', False):
            layers.append(ChannelAttention(
                num_channels=out_channels,
                reduction_ratio=8
            ))

        return nn.Sequential(*layers)

    def _build_cnn(self, config: Dict[str, Any]) -> nn.Module:
        """Build the CNN architecture with channel groups and attention.

        Constructs a CNN with the following components:
        1. Parallel processing of channel groups
        2. Shared convolutional layers
        3. Optional temporal attention

        Args:
            config: Configuration dictionary containing:
                - channel_groups: Dict of channel group configurations
                - conv_layers: List of dicts for shared conv layers
                - pooling: Type of pooling ('max' or 'avg')
                - dropout: Dropout probability
                - activation: Activation function ('relu' or 'leaky_relu')
                - use_channel_attention: Whether to use channel attention
                - use_temporal_attention: Whether to use temporal attention
                - temporal_attention_heads: Number of attention heads
                - temporal_attention_dropout: Dropout for attention

        Returns:
            A module that processes the input through the CNN architecture
        """
        # Initialize channel groups if specified
        if 'channel_groups' in config and config['channel_groups']:
            self.channel_groups = nn.ModuleDict()
            for group_name, group_cfg in config['channel_groups'].items():
                # Create a processing block for each channel group
                self.channel_groups[group_name] = self._build_channel_group(
                    group_cfg, config
                )

            # Calculate total output channels from all groups
            total_out_channels = sum(
                cfg['out_channels'] for cfg in config['channel_groups'].values()
            )
            in_channels = total_out_channels
        else:
            self.channel_groups = None
            in_channels = self.num_input_channels

        # Shared convolutional layers
        shared_layers = []

        for i, layer_cfg in enumerate(config['conv_layers']):
            # Add conv layer
            shared_layers.extend([
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=layer_cfg['out_channels'],
                    kernel_size=layer_cfg['kernel_size'],
                    stride=layer_cfg.get('stride', 1),
                    padding=layer_cfg.get('padding', 0),
                    dilation=layer_cfg.get('dilation', 1),
                    groups=layer_cfg.get('groups', 1),
                    bias=layer_cfg.get('bias', True)
                ),
                nn.BatchNorm2d(layer_cfg['out_channels'])
            ])

            # Add activation
            if config.get('activation', 'leaky_relu') == 'leaky_relu':
                shared_layers.append(nn.LeakyReLU(0.1, inplace=True))
            else:
                shared_layers.append(nn.ReLU(inplace=True))

            # Add pooling if specified
            if 'pooling' in layer_cfg:
                if layer_cfg['pooling'] == 'max':
                    shared_layers.append(
                        nn.MaxPool2d(
                            kernel_size=layer_cfg.get('pool_kernel', 2),
                            stride=layer_cfg.get('pool_stride', 2)
                        )
                    )
                elif layer_cfg['pooling'] == 'avg':
                    shared_layers.append(
                        nn.AvgPool2d(
                            kernel_size=layer_cfg.get('pool_kernel', 2),
                            stride=layer_cfg.get('pool_stride', 2)
                        )
                    )

            # Add dropout if specified
            if 'dropout' in layer_cfg and layer_cfg['dropout'] > 0:
                shared_layers.append(nn.Dropout2d(layer_cfg['dropout']))

            # Add channel attention if enabled
            if config.get('use_channel_attention', False):
                shared_layers.append(
                    ChannelAttention(num_channels=layer_cfg['out_channels'])
                )

            # Update input channels for next layer
            in_channels = layer_cfg['out_channels']

        # Add global average pooling and flatten
        shared_layers.extend([
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        ])

        # Combine into sequential
        self.shared_cnn = nn.Sequential(*shared_layers)

        # Add temporal attention if enabled
        self.temporal_attention = None
        if config.get('use_temporal_attention', False):
            # Calculate the feature dimension after CNN
            with th.no_grad():
                dummy = th.zeros(1, self.num_input_channels, 32, 32)  # Assuming min 32x32 input
                if hasattr(self, 'channel_groups') and self.channel_groups is not None:
                    # Process through channel groups first
                    group_outputs = []
                    for group_name, group in self.channel_groups.items():
                        group_outputs.append(group(dummy))
                    dummy = th.cat(group_outputs, dim=1)
                dummy = self.shared_cnn(dummy)
                temporal_dim = dummy.size(1)

            self.temporal_attention = TemporalAttention(
                num_features=temporal_dim,
                num_heads=config.get('temporal_attention_heads', 4),
                dropout=config.get('temporal_attention_dropout', 0.1)
            )

        return self

    def _initialize_weights(self) -> None:
        """Initialize weights for Conv2d and Linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, observations) -> Tensor:
        """Forward pass through the feature extractor.

        Processes input through:
        1. Channel group processing (if enabled)
        2. Shared CNN layers
        3. Temporal attention (if enabled)
        4. Vector feature processing
        5. Feature combination

        Args:
            observations: Dictionary containing:
                - 'image_features': Input tensor of shape (batch_size, C, H, W)
                - 'vector_features': Input tensor of shape (batch_size, vector_dim)

        Returns:
            Extracted features of shape (batch_size, features_dim)
        """
        # Extract inputs - Handle both Dict and Box observations
        if isinstance(observations, dict):
            image_features = observations["image_features"]
            vector_features = observations.get("vector_features", th.zeros(observations["image_features"].shape[0], self.vector_features_dim, device=observations["image_features"].device))
        else:
            # Box Tensor: treat as image, create empty vector
            image_features = observations
            vector_features = th.zeros(image_features.shape[0], getattr(self, 'vector_features_dim', 64), device=image_features.device)

        # Check for NaN/Inf values in input features and clip extreme values
        image_features = th.nan_to_num(image_features, nan=0.0, posinf=1e6, neginf=-1e6)
        if not th.all(th.isfinite(image_features)):
            logger.warning("Non-finite values detected in image_features")
            image_features = th.clamp(image_features, -1e5, 1e5)

        vector_features = th.nan_to_num(vector_features, nan=0.0, posinf=1e6, neginf=-1e6)
        if not th.all(th.isfinite(vector_features)):
            logger.warning("Non-finite values detected in vector_features")
            vector_features = th.clamp(vector_features, -1e5, 1e5)

        # Process image features through channel groups if enabled
        if hasattr(self, 'channel_groups') and self.channel_groups is not None:
            group_outputs = []
            for group_name, group in self.channel_groups.items():
                # Extract channels for this group
                group_indices = self.cnn_config['channel_groups'][group_name]['indices']
                group_input = image_features[:, group_indices, :, :]
                group_outputs.append(group(group_input))

            # Concatenate all group outputs along channel dimension
            cnn_input = th.cat(group_outputs, dim=1)
        else:
            cnn_input = image_features

        # Process through shared CNN layers
        cnn_features = self.shared_cnn(cnn_input)

        # Apply temporal attention if enabled
        if self.temporal_attention is not None:
            # Reshape for temporal attention (add sequence dimension)
            seq_len = cnn_features.size(1) // self.features_dim
            cnn_features = cnn_features.view(cnn_features.size(0), seq_len, -1)

            # Apply temporal attention
            cnn_features = self.temporal_attention(cnn_features)

            # Flatten back
            cnn_features = cnn_features.reshape(cnn_features.size(0), -1)

        # Process vector features through MLP
        vector_features = self.vector_fc(vector_features)

        # Combine features
        combined = th.cat([cnn_features, vector_features], dim=1)

        # Process through final fully connected layers
        features = self.combined_fc(combined)

        # Debug logging
        if self.training:
            logger.debug(f"CNN input shape: {image_features.shape}")
            if hasattr(self, 'channel_groups') and self.channel_groups is not None:
                logger.debug(f"Processed channel groups, combined shape: {cnn_input.shape}")
            logger.debug(f"CNN features shape: {cnn_features.shape}")
            if self.temporal_attention is not None:
                logger.debug(f"After temporal attention: {cnn_features.shape}")
            logger.debug(f"Vector features shape: {vector_features.shape}")
            logger.debug(f"Combined features shape: {combined.shape}")
            logger.debug(f"Output features shape: {features.shape}")

        return features

class MultiTimeframeCNN(nn.Module):
    """Applique un CNN 1D distinct à chaque timeframe pour extraire les features."""
    def __init__(self, n_timeframes: int, n_features: int, window_sizes: List[int]):
        super().__init__()
        self.n_timeframes = n_timeframes
        self.n_features = n_features
        self.window_sizes = window_sizes

        self.tf_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(n_features, 32, kernel_size=3, padding=1),
                nn.BatchNorm1d(32),
                nn.ReLU(),
                nn.Conv1d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten()
            ) for _ in range(n_timeframes)
        ])

    def forward(self, observations: Dict[str, th.Tensor]) -> th.Tensor:
        """Traite chaque timeframe avec son CNN dédié."""
        tf_features = []
        # Itérer sur les timeframes dans un ordre défini pour la cohérence
        sorted_timeframes = sorted(observations.keys())
        for i, tf_name in enumerate(sorted_timeframes):
            # Input shape pour Conv1d: (batch, channels, length)
            # Notre observation est (batch, length, channels), donc on permute
            tf_data = observations[tf_name]
            
            # Ajoute une dimension de batch si elle est manquante
            if tf_data.dim() == 2:
                tf_data = tf_data.unsqueeze(0)

            tf_data = tf_data.permute(0, 2, 1)
            features = self.tf_convs[i](tf_data)
            tf_features.append(features)
        
        # Concaténer les features de tous les timeframes
        return th.cat(tf_features, dim=1)

class TemporalFusionExtractor(BaseFeaturesExtractor):
    """
    Extracteur de features qui combine un CNN multi-timeframe avec une couche de fusion.
    Prend en entrée un dictionnaire d'observations (une par timeframe).

    Supports FiLM (Feature-wise Linear Modulation) when a 'context_vector' key
    is present in the observation dict.  The context encodes high-level market
    regime info (volatility, trend, ADX, regime_score, drawdown) and is used to
    dynamically modulate the CNN features before fusion with the portfolio state.
    """
    CONTEXT_KEY = "context_vector"
    DEFAULT_CONTEXT_DIM = 17

    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 128):
        super().__init__(observation_space, features_dim)

        # Séparer les clés de timeframes et les autres (ex: portfolio_state)
        self.timeframe_keys = [k for k, v in observation_space.spaces.items() if len(v.shape) == 2]
        self.portfolio_state_key = 'portfolio_state'
        
        if self.portfolio_state_key not in observation_space.spaces:
            raise ValueError(f"'{self.portfolio_state_key}' not found in observation space.")

        n_timeframes = len(self.timeframe_keys)
        
        # S'assurer qu'on a au moins un timeframe
        if n_timeframes == 0:
            raise ValueError("No 2D timeframe data found in observation space.")

        # Dimensions des données de marché (on suppose qu'elles sont identiques)
        sample_tf_space = observation_space.spaces[self.timeframe_keys[0]]
        n_features = sample_tf_space.shape[1]
        window_sizes = [observation_space.spaces[tf].shape[0] for tf in self.timeframe_keys]

        # Module CNN Multi-Timeframe
        self.multitimeframe_cnn = MultiTimeframeCNN(n_timeframes, n_features, window_sizes)

        # Calculer la dimension de sortie du CNN
        cnn_output_dim = n_timeframes * 64

        # Dimension de l'état du portefeuille
        portfolio_state_dim = observation_space.spaces[self.portfolio_state_key].shape[0]

        # --- FiLM contextual modulation ---
        if self.CONTEXT_KEY in observation_space.spaces:
            self.context_dim = observation_space.spaces[self.CONTEXT_KEY].shape[0]
        else:
            self.context_dim = self.DEFAULT_CONTEXT_DIM
        self.film_layer = FiLMLayer(
            context_dim=self.context_dim,
            feature_dim=cnn_output_dim,
            hidden_dim=128,
        )

        # Couche de fusion intermédiaire pour apprendre les interactions entre les timeframes
        self.inter_timeframe_fusion_layer = nn.Sequential(
            nn.Linear(cnn_output_dim, 128),
            nn.ReLU(),
            nn.LayerNorm(128),
        )

        # Couche de fusion finale pour combiner les features des timeframes et l'état du portefeuille
        self.fusion_layer = nn.Sequential(
            nn.Linear(128 + portfolio_state_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: Dict[str, th.Tensor]) -> th.Tensor:
        """
        Le forward pass de l'extracteur.
        `observations` est un dictionnaire de tenseurs, une clé par timeframe.

        Pipeline:
        1. Per-timeframe CNN encoding.
        2. FiLM modulation with context_vector (zeros if absent).
        3. Inter-timeframe fusion.
        4. Concatenation with portfolio_state.
        5. Final fusion FC head.
        """
        # Séparer les observations du marché de l'état du portefeuille
        market_observations = {k: observations[k] for k in self.timeframe_keys}
        portfolio_state = observations[self.portfolio_state_key]

        # 1. Extraction des features par les CNNs pour chaque timeframe
        cnn_features = self.multitimeframe_cnn(market_observations)

        # 2. FiLM modulation with context vector
        if self.CONTEXT_KEY in observations:
            context = observations[self.CONTEXT_KEY].to(dtype=th.float32)
            if context.dim() == 1:
                context = context.unsqueeze(0)
        else:
            # Generate zero context on the correct device
            context = th.zeros(
                (cnn_features.shape[0], self.context_dim),
                device=cnn_features.device,
                dtype=th.float32,
            )
        cnn_features = self.film_layer(cnn_features, context)

        # 3. Fusion intermédiaire des features des différents timeframes
        timeframe_fused_features = self.inter_timeframe_fusion_layer(cnn_features)

        # 4. Concaténer les features fusionnées avec l'état du portefeuille
        # Assurer que portfolio_state a une dimension de batch si elle est manquante
        if portfolio_state.dim() == 1:
            portfolio_state = portfolio_state.unsqueeze(0)
            
        combined_features = th.cat([timeframe_fused_features, portfolio_state], dim=1)

        # 5. Fusion des features
        fused_features = self.fusion_layer(combined_features)

        return fused_features


# ==============================================================================
# META-RL: FiLM Layer + Contextual Temporal Fusion Extractor
# ==============================================================================

class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation (FiLM).

    Allows the network to modulate its own feature maps based on a market
    context vector (regime, volatility, trend, ADX, drawdown).  The network
    learns Gamma (scale) and Beta (shift) parameters from the context,
    enabling dynamic feature adaptation without hand-crafted rules.

    Reference: Perez et al., "FiLM: Visual Reasoning with a General
    Conditioning Layer", AAAI 2018.
    """

    def __init__(self, context_dim: int, feature_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.film_gen = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, feature_dim * 2),  # *2 for gamma + beta
        )

    def forward(self, features: Tensor, context: Tensor) -> Tensor:
        """Modulate *features* with gamma/beta derived from *context*.

        Args:
            features: [B, feature_dim] – CNN output features.
            context:  [B, context_dim] – market context vector.

        Returns:
            Modulated features: F' = F * (1 + gamma) + beta
        """
        film_params = self.film_gen(context)
        gamma, beta = th.chunk(film_params, 2, dim=-1)
        return features * (1.0 + gamma) + beta


class HierarchicalCrossAttention(nn.Module):
    """Hierarchical cross-attention for multi-timeframe fusion.

    Uses the shortest timeframe (5m) features as **Query** and the longer
    timeframes (1h, 4h) as **Key / Value**.  This lets the model learn which
    higher-timeframe context is relevant for each fast-timeframe feature,
    replacing the naive ``torch.cat`` that threw away temporal hierarchy.

    Args:
        embed_dim:  Dimension of per-timeframe CNN embeddings.
        num_heads:  Number of attention heads (must divide embed_dim).
        dropout:    Dropout on attention weights.
    """

    def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        # C9: LayerNorm on Q and K before dot product to prevent softmax saturation
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.norm_out = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, query: Tensor, key_value: Tensor) -> Tensor:
        """
        Args:
            query:     [B, 1, D] – fast-timeframe (5m) embedding.
            key_value: [B, N_kv, D] – slower-timeframe embeddings (1h, 4h).

        Returns:
            [B, D] – attended output (squeezed from seq-len 1).
        """
        q = self.norm_q(query)
        kv = self.norm_kv(key_value)
        attn_out, _ = self.attn(q, kv, kv)
        x = query + attn_out                 # residual
        x = x + self.ffn(self.norm_out(x))   # FFN residual
        return x.squeeze(1)                   # [B, D]


class ContextualTemporalFusionExtractor(BaseFeaturesExtractor):
    """State-of-the-art feature extractor for ADAN.

    Architecture (v2 – hierarchical cross-attention):
    1. **Per-timeframe CNN encoders** produce a fixed-size embedding per
       timeframe.
    2. **Hierarchical cross-attention**: the 5m embedding queries the
       1h / 4h embeddings so the model learns *which* higher-timeframe
       context matters for each fast bar.
    3. **FiLM modulation**: the cross-attention output is modulated by the
       market context vector (volatility, trend, ADX, regime, drawdown).
    4. **Portfolio fusion**: the modulated representation is concatenated
       with projected portfolio state + context vector and passed through a
       final FC head.

    Expected observation keys (``gym.spaces.Dict``):
        ``'5m'``             : [B, window_5m, n_features]
        ``'1h'``             : [B, window_1h, n_features]
        ``'4h'``             : [B, window_4h, n_features]
        ``'portfolio_state'``: [B, portfolio_dim]
        ``'context_vector'`` : [B, context_dim]  *(optional – zeros if absent)*
    """

    # Class-level defaults for the observation contract.
    STRICT_TIMEFRAME_KEYS = ("5m", "1h", "4h")
    DEFAULT_CONTEXT_DIM = 17

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        features_dim: int = 256,
        context_dim: int = 5,
        cnn_hidden: int = 128,
        dropout: float = 0.2,
        use_temporal_lstm: bool = False,
        lstm_hidden: int = 128,
        s1_dim: int = 6,
        strict_btc: bool = False,
    ) -> None:
        super().__init__(observation_space, features_dim)

        # ---- discover available keys ----
        self.timeframe_keys = [
            k for k in (self.STRICT_TIMEFRAME_KEYS + (("1d",) if strict_btc else ()))
            if k in observation_space.spaces
        ]
        assert len(self.timeframe_keys) > 0, (
            "At least one timeframe key ('5m', '1h', '4h') must be present "
            "in observation_space."
        )
        self.portfolio_key = "portfolio_state"
        self.context_key = "context_vector"

        # ---- dimensions ----
        sample_shape = observation_space.spaces[self.timeframe_keys[0]].shape
        n_features = sample_shape[-1]  # last dim = feature count per bar
        portfolio_dim = observation_space.spaces[self.portfolio_key].shape[0]

        # Context dimension: use observation space if present, else default.
        if self.context_key in observation_space.spaces:
            self.context_dim = observation_space.spaces[self.context_key].shape[0]
        else:
            self.context_dim = context_dim

        self.use_temporal_lstm = bool(use_temporal_lstm)
        self.s1_key = "s1_plan_scores"
        self.s1_dim = int(s1_dim)
        self.lstm_hidden = int(lstm_hidden)

        # Optional causal LSTM over the 5m sequence. It runs after the 5m
        # temporal CNN and before cross-attention/FiLM.
        if self.use_temporal_lstm:
            self.temporal_lstm = nn.LSTM(
                input_size=cnn_hidden,
                hidden_size=self.lstm_hidden,
                num_layers=1,
                batch_first=True,
            )
            temporal_cnn_out = self.lstm_hidden
            self.temporal_cnn = nn.Sequential(
                nn.Conv1d(n_features, 64, kernel_size=3, padding=1),
                nn.BatchNorm1d(64),
                nn.SiLU(inplace=True),
                nn.Conv1d(64, cnn_hidden, kernel_size=3, padding=1),
                nn.BatchNorm1d(cnn_hidden),
                nn.SiLU(inplace=True),
            )
        else:
            temporal_cnn_out = cnn_hidden
            self.temporal_cnn = None
            self.temporal_lstm = None

        # ---- Per-timeframe CNN encoders ----
        self.cnn_layers = nn.ModuleDict()
        for tf in self.timeframe_keys:
            if strict_btc and tf == "5m" and self.use_temporal_lstm:
                continue  # The active branch is temporal_cnn -> temporal_lstm.
            self.cnn_layers[tf] = nn.Sequential(
                nn.Conv1d(n_features, 64, kernel_size=3, padding=1),
                nn.BatchNorm1d(64),
                nn.LeakyReLU(inplace=True),
                nn.Conv1d(64, cnn_hidden, kernel_size=3, padding=1),
                nn.BatchNorm1d(cnn_hidden),
                nn.LeakyReLU(inplace=True),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
            )

        # ---- Hierarchical cross-attention ----
        # 5m = Query, [1h, 4h] = Key/Value
        self.market_recent = ('chart_plan' in observation_space.spaces and
                              observation_space.spaces['chart_plan'].shape==(11,))
        self.cross_attention = HierarchicalCrossAttention(
            embed_dim=cnn_hidden,
            num_heads=4,
            dropout=dropout,
        )

        # ---- FiLM contextual modulation (on cross-attn output) ----
        self.film_layer = FiLMLayer(
            context_dim=self.context_dim,
            feature_dim=cnn_hidden,
            hidden_dim=128,
        )

        # ---- Portfolio projector ----
        self.portfolio_proj = nn.Sequential(
            nn.Linear(portfolio_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        # ---- Context projector (additive branch) ----
        self.context_proj = nn.Sequential(
            nn.Linear(self.context_dim, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
        )

        # Optional System One projection. The key is included in the fusion
        # only when the observation space exposes it.
        if self.s1_key in observation_space.spaces:
            s1_shape = observation_space.spaces[self.s1_key].shape
            if s1_shape:
                self.s1_dim = int(s1_shape[0])
        self.s1_proj = nn.Sequential(
            nn.Linear(self.s1_dim, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
        )

        # ---- Final fusion head ----
        fusion_in = cnn_hidden + 64 + 32 + 32  # cross-attn + portfolio + context + S1
        if 'chart_features' in observation_space.spaces:
            width=observation_space.spaces['chart_features'].shape[0]
            if 'chart_plan' in observation_space.spaces:
                from ..training.btc_perception import ChartAdapter
                self.chart_proj=ChartAdapter()
                plan_width=observation_space.spaces['chart_plan'].shape[0]
                self.plan_proj=nn.Sequential(nn.Linear(plan_width+32+17,64),nn.SiLU(),nn.Linear(64,64))
                # GroupNorm has the same semantics at collection and update time.
                for parent in [self.temporal_cnn,*self.cnn_layers.values()]:
                    for j,m in enumerate(parent):
                        if isinstance(m,nn.BatchNorm1d):
                            parent[j]=nn.GroupNorm(8,m.num_features)
            else:
                self.chart_proj = nn.Sequential(nn.Linear(width,64), nn.LayerNorm(64),nn.SiLU())
            fusion_in += 64
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(inplace=True),
        )

        # ---------------------------------------------------------------
        # Auxiliary forward-prediction head (NOT a world model — see below).
        # Audit anomaly #6 — there is NO mini-DreamerV3 / RSSM in this repo.
        # Despite the marketing label "World-Model head", what's actually
        # implemented is a small MSE next-step predictor used as an auxiliary
        # loss to regularize the backbone. It is fully connected to the loss
        # via _last_aux_prediction → compute_aux_loss() → PPO total loss.
        # No imagination rollouts, no latent dynamics, no separate world-model
        # update — that "Mini DreamerV3" claim was bogus and the code below
        # is the honest scope: a 2-layer MLP predicting next-candle log-return.
        # ---------------------------------------------------------------
        self.forward_predictor = nn.Sequential(
            nn.Linear(features_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128,4 if hasattr(self,'plan_proj') else 1),  # D: return, high, low, Arena
        )
        # Cache for the auxiliary loss computation
        self._last_aux_prediction: th.Tensor | None = None

        # weight init
        self._init_weights()

    # ------------------------------------------------------------------
    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    def forward(self, observations: dict) -> Tensor:
        """Forward pass with hierarchical cross-attention.

        1. Encode each timeframe with its CNN  -> [B, cnn_hidden] each.
        2. Use 5m embedding as Query; stack 1h/4h as Key/Value.
        3. Cross-attention produces a single [B, cnn_hidden] vector.
        4. FiLM-modulate with market context.
        5. Fuse with portfolio + context projection.
        """
        # 1. Per-timeframe CNN encoding
        tf_embeddings: Dict[str, Tensor] = {}
        for tf in self.timeframe_keys:
            x = observations[tf]
            if x.dim() == 2:
                x = x.unsqueeze(0)
            x = th.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
            x = x.permute(0, 2, 1).to(dtype=th.float32)  # [B, C, L]
            if tf == "5m" and self.use_temporal_lstm:
                temporal = self.temporal_cnn(x)               # [B, cnn_hidden, L]
                temporal = temporal.permute(0, 2, 1)           # [B, L, cnn_hidden]
                _, (hidden, _) = self.temporal_lstm(temporal)
                tf_embeddings[tf] = hidden[-1]                 # [B, lstm_hidden]
            else:
                if self.market_recent:
                    # Keep the latest local response alongside the average window.
                    cnn=self.cnn_layers[tf]
                    local=cnn[:-2](x)
                    tf_embeddings[tf]=.5*(local.mean(-1)+local[:,:,-1])
                else:
                    tf_embeddings[tf] = self.cnn_layers[tf](x)     # [B, cnn_hidden]

        # 2. Hierarchical cross-attention
        #    Query = fastest timeframe (5m), KV = slower (1h, 4h)
        query_key = self.timeframe_keys[0]       # "5m"
        kv_keys = self.timeframe_keys[1:]        # ["1h", "4h"]

        query_emb = tf_embeddings[query_key].unsqueeze(1)  # [B, 1, D]

        if len(kv_keys) > 0:
            kv_list = [tf_embeddings[k].unsqueeze(1) for k in kv_keys]
            kv_emb = th.cat(kv_list, dim=1)      # [B, N_kv, D]
            attended = self.cross_attention(query_emb, kv_emb)  # [B, D]
        else:
            # Fallback: only one timeframe available
            attended = query_emb.squeeze(1)

        # 3. Context vector
        if self.context_key in observations:
            context = observations[self.context_key].to(dtype=th.float32)
            if context.dim() == 1:
                context = context.unsqueeze(0)
        else:
            context = th.zeros(
                (attended.shape[0], self.context_dim),
                device=attended.device,
                dtype=th.float32,
            )

        # 4. FiLM modulation
        modulated = self.film_layer(attended, context)

        # 5. Portfolio
        portfolio = observations[self.portfolio_key].to(dtype=th.float32)
        if portfolio.dim() == 1:
            portfolio = portfolio.unsqueeze(0)
        portfolio = th.nan_to_num(portfolio, nan=0.0, posinf=1.0, neginf=-1.0)
        portfolio_emb = self.portfolio_proj(portfolio)

        # 6. Context projection (additive information branch)
        context_emb = self.context_proj(context)

        # 7. Fuse
        if self.s1_key in observations:
            s1 = observations[self.s1_key].to(dtype=th.float32)
            if s1.dim() == 1:
                s1 = s1.unsqueeze(0)
            s1 = th.nan_to_num(s1, nan=0.0, posinf=1.0, neginf=-1.0)
            s1_emb = self.s1_proj(s1)
        else:
            s1_emb = th.zeros(
                (modulated.shape[0], 32),
                device=modulated.device,
                dtype=modulated.dtype,
            )
        fused = th.cat([modulated, portfolio_emb, context_emb, s1_emb], dim=1)
        if hasattr(self, 'chart_proj'):
            charts = observations['chart_features'].to(dtype=th.float32)
            if charts.dim()==1:
                charts=charts.unsqueeze(0)
            chart=self.chart_proj(charts)
            if hasattr(self,'plan_proj'):
                plan=observations['chart_plan'].float()
                chart=chart*(1+self.plan_proj(th.cat([plan,s1_emb,context],1)).tanh())
            fused=th.cat([fused,chart],dim=1)
        features = self.fusion(fused)

        # 8. Auxiliary next-return prediction head (MSE regularizer, NOT a world model).
        self._last_aux_prediction = self.forward_predictor(features)

        return features

    # ------------------------------------------------------------------
    # Auxiliary next-return MSE loss (regularizer, NOT a world model).
    # ------------------------------------------------------------------
    def compute_auxiliary_loss(
        self, target_log_returns: th.Tensor
    ) -> th.Tensor:
        """Compute MSE between the forward predictor output and actual
        next-candle log returns.

        Args:
            target_log_returns: [B, 1] tensor of true next-bar log-returns.

        Returns:
            Scalar MSE loss tensor.
        """
        if self._last_aux_prediction is None:
            return th.tensor(0.0, requires_grad=True)
        pred = self._last_aux_prediction
        target = target_log_returns.to(pred.device, dtype=pred.dtype)
        if target.dim() == 1:
            target = target.unsqueeze(-1)
        return F.mse_loss(pred, target)


# =====================================================================
# SOTA 2026: WorldModelPPO -- PPO with REAL auxiliary forward-prediction loss
# The auxiliary loss IS backpropagated through the feature extractor,
# forcing the CNN backbone to learn predictive representations.
# =====================================================================
try:
    from stable_baselines3 import PPO as _BasePPO
    import torch as _torch
    import torch.nn.functional as _F
    import numpy as _np
    import os as _os
    from gymnasium import spaces as _spaces
    from stable_baselines3.common.utils import explained_variance as _explained_variance

    class WorldModelPPO(_BasePPO):
        """PPO subclass that backpropagates an auxiliary forward-prediction
        MSE loss alongside the standard PPO losses. (Auxiliary head only —
        NOT a world model, no imagination rollouts, no latent dynamics.)

        After each PPO train() epoch, an extra gradient step is performed:
          1. Sample a mini-batch from the rollout buffer.
          2. Run it through the policy to populate _last_aux_prediction.
          3. Compute target = actual next-step log-return from rewards/values.
          4. aux_loss = MSE(prediction, target) * aux_loss_coef.
          5. Backpropagate and step the optimiser.

        This ensures the CNN/Cross-Attention backbone learns to predict
        future returns, not just maximise immediate reward.
        """

        def __init__(self, *args, aux_loss_coef: float = 0.1, **kwargs):
            super().__init__(*args, **kwargs)
            self.aux_loss_coef = aux_loss_coef
            self._aux_loss_history: list = []
            # ================= V15 L2 ACTION ANCHOR (loss-level) =================
            # ETAPE 2 fix (2026-07-07): the directional collapse is architectural.
            # ETAPE 1 proved the env is sane (AlwaysLong termRet -35% << Flat 0%),
            # so a0_mean -> +6.23 is pure PPO log-prob cheating: the Gaussian mean
            # can flee to +inf because clip([-1,1]) makes every mu>1 map to the same
            # executed action, while the importance ratio pi/pi_old stays ~1 (both
            # far-off Gaussians) so PPO clipping never bites and entropy (a function
            # of sigma only) exerts NO restoring force on mu.
            #
            # Reward-level anchors (V14) were diluted by GAE/discount/VF. This L2
            # term is added DIRECTLY to the actor loss (above the advantage), so no
            # bull rally can mask it. anchor_loss = lambda * (mu**2).mean().
            # lambda=0 (default) => term is exactly 0 => identical to vanilla PPO.
            self.anchor_lambda = float(_os.environ.get("ADAN_L2_ANCHOR_LAMBDA", "0.0") or 0.0)
            self._a0_mean_hist: list = []
            self._a0_std_hist: list = []
            if self.anchor_lambda > 0.0:
                logger.warning(
                    "[L2_ANCHOR] loss-level action anchor ON: lambda=%.4f "
                    "(added to main PPO actor loss, above advantage)",
                    self.anchor_lambda,
                )

        @staticmethod
        def _distribution_mu_std(policy, observations):
            """Return (mu, std) of the current action distribution for a batch.

            mu is the RAW pre-squash Gaussian mean (the quantity that flees to
            +6.23). Works for DiagGaussian and gSDE (StateDependentNoise) which
            both expose ``.distribution`` as a torch ``Normal`` after
            ``get_distribution``. Returns (None, None) if introspection fails so
            the anchor degrades gracefully to a no-op rather than crashing.
            """
            try:
                dist = policy.get_distribution(observations)
                inner = getattr(dist, "distribution", None)
                if inner is None:
                    return None, None
                mu = getattr(inner, "mean", None)
                std = getattr(inner, "stddev", None)
                if std is None:
                    std = getattr(inner, "scale", None)
                return mu, std
            except Exception:
                return None, None

        def train(self) -> None:
            """PPO training with a loss-level L2 action anchor (V15) + aux MSE.

            This is a faithful re-implementation of SB3 2.8.0 ``PPO.train`` (so KL
            early-stopping, clip ranges, advantage normalisation, value clipping
            and all logging are byte-for-byte preserved) with ONE surgical
            addition: ``anchor_loss = lambda * (mu**2).mean()`` is added to the
            main ``loss`` BEFORE ``loss.backward()``. The gradient of this term
            flows directly onto the action-head mean parameters, ABOVE the
            advantage / GAE / value-function chain — which is exactly why the
            V14 reward-level anchor failed and this one should not.

            When ``anchor_lambda == 0`` the added term is identically zero, so the
            update is bit-identical to vanilla PPO (safe default / A-B control).
            """
            if hasattr(self.policy, 'masked'):
                from ..training.btc_masked import auxiliary
                if hasattr(self.policy,'timing') or hasattr(self.policy,'response'):
                    from ..training.btc_hierarchical import actor_advantages
                    self.rollout_buffer.advantages[:,0]=actor_advantages(self.rollout_buffer)
                super().train()
                if hasattr(self.policy,'base_response'):
                    from ..training.btc_cycle import isolated_auxiliary
                    isolated_auxiliary(self)
                else:
                    auxiliary(self)
                return
            # ---- SB3 2.8.0 PPO.train() faithful body -----------------------
            self.policy.set_training_mode(True)
            self._update_learning_rate(self.policy.optimizer)
            clip_range = self.clip_range(self._current_progress_remaining)
            if self.clip_range_vf is not None:
                clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

            entropy_losses = []
            pg_losses, value_losses = [], []
            clip_fractions = []
            anchor_losses = []
            a0_mean_batch = []
            a0_std_batch = []
            # ---- Critic/Advantage probe accumulators (Q1 & Q2) ----
            adv_buy_batch, adv_sell_batch, adv_hold_batch = [], [], []
            v_buy_batch, v_sell_batch = [], []
            n_buy_batch = n_sell_batch = n_hold_batch = 0
            # ---- V17 #4 mu-distribution probe accumulators ----
            # mu_pre  = pre-squash Gaussian mean (a0) BEFORE noise
            # tanh_mu = tanh(a0) = deterministic bounded equivalent
            # sampled = actual (post-noise) sampled a0 fed to the env
            mu_pre_batch, tanh_mu_batch, sampled_batch = [], [], []
            continue_training = True

            for epoch in range(self.n_epochs):
                approx_kl_divs = []
                for rollout_data in self.rollout_buffer.get(self.batch_size):
                    actions = rollout_data.actions
                    if isinstance(self.action_space, _spaces.Discrete):
                        actions = rollout_data.actions.long().flatten()

                    # gSDE: resample the noise matrix each optimisation batch.
                    if self.use_sde:
                        self.policy.reset_noise(self.batch_size)

                    values, log_prob, entropy = self.policy.evaluate_actions(
                        rollout_data.observations, actions
                    )
                    values = values.flatten()

                    advantages = rollout_data.advantages
                    if self.normalize_advantage and len(advantages) > 1:
                        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                    # ===== CRITIC/ADVANTAGE PROBE (Q1 & Q2) =====
                    # The behavioral collapse (pct_buy>0.85 @15k) precedes the
                    # numeric one. If adv_BUY >> adv_SELL systematically, the
                    # root cause is Reward/Critic, NOT the actor. We slice the
                    # rollout by the executed a0 direction and accumulate the
                    # advantage / value per direction. Uses UN-normalized values
                    # and the (post-norm) advantages actually fed to PPO.
                    with _torch.no_grad():
                        _raw_act = rollout_data.actions
                        _a0_dir = _raw_act[:, 0] if _raw_act.dim() > 1 else _raw_act
                        _a0_dir = _a0_dir.flatten()
                        _is_buy = _a0_dir > 0.1
                        _is_sell = _a0_dir < -0.1
                        _is_hold = (~_is_buy) & (~_is_sell)
                        if _is_buy.any():
                            adv_buy_batch.append(float(advantages[_is_buy].mean().item()))
                            v_buy_batch.append(float(values[_is_buy].mean().item()))
                            n_buy_batch += int(_is_buy.sum().item())
                        if _is_sell.any():
                            adv_sell_batch.append(float(advantages[_is_sell].mean().item()))
                            v_sell_batch.append(float(values[_is_sell].mean().item()))
                            n_sell_batch += int(_is_sell.sum().item())
                        if _is_hold.any():
                            adv_hold_batch.append(float(advantages[_is_hold].mean().item()))
                            n_hold_batch += int(_is_hold.sum().item())
                    # ============================================

                    ratio = _torch.exp(log_prob - rollout_data.old_log_prob)
                    policy_loss_1 = advantages * ratio
                    policy_loss_2 = advantages * _torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
                    policy_loss = -_torch.min(policy_loss_1, policy_loss_2).mean()

                    pg_losses.append(policy_loss.item())
                    clip_fraction = _torch.mean((_torch.abs(ratio - 1) > clip_range).float()).item()
                    clip_fractions.append(clip_fraction)

                    if self.clip_range_vf is None:
                        values_pred = values
                    else:
                        values_pred = rollout_data.old_values + _torch.clamp(
                            values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                        )
                    value_loss = _F.mse_loss(rollout_data.returns, values_pred)
                    value_losses.append(value_loss.item())

                    if entropy is None:
                        entropy_loss = -_torch.mean(-log_prob)
                    else:
                        entropy_loss = -_torch.mean(entropy)
                    entropy_losses.append(entropy_loss.item())

                    loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

                    # ============ V15 L2 ACTION ANCHOR (the surgery) ============
                    # mu = raw pre-squash Gaussian mean for THIS mini-batch.
                    mu, std = self._distribution_mu_std(
                        self.policy, rollout_data.observations
                    )
                    if mu is not None:
                        # a0 = first action dim (direction). Anchor on the WHOLE
                        # action vector's mean is fine (dims 1-4 are also bounded
                        # in [-1,1] by the env), but we log a0 specifically.
                        with _torch.no_grad():
                            a0 = mu[:, 0] if mu.dim() > 1 else mu
                            a0_mean_batch.append(float(a0.mean().item()))
                            if std is not None:
                                s0 = std[:, 0] if std.dim() > 1 else std
                                a0_std_batch.append(float(s0.mean().item()))
                            # V17 #4: collect the mu-distribution stages.
                            mu_pre_batch.append(a0.detach().cpu())
                            tanh_mu_batch.append(_torch.tanh(a0).detach().cpu())
                            _samp = rollout_data.actions
                            _samp0 = _samp[:, 0] if _samp.dim() > 1 else _samp
                            sampled_batch.append(_samp0.flatten().detach().cpu())
                        if self.anchor_lambda > 0.0:
                            anchor_loss = self.anchor_lambda * (mu ** 2).mean()
                            loss = loss + anchor_loss
                            anchor_losses.append(float(anchor_loss.item()))
                    # ============================================================

                    with _torch.no_grad():
                        log_ratio = log_prob - rollout_data.old_log_prob
                        approx_kl_div = _torch.mean((_torch.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                        approx_kl_divs.append(approx_kl_div)

                    if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                        continue_training = False
                        if self.verbose >= 1:
                            print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                        break

                    self.policy.optimizer.zero_grad()
                    loss.backward()
                    _torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                    self.policy.optimizer.step()

                self._n_updates += 1
                if not continue_training:
                    break

            explained_var = _explained_variance(
                self.rollout_buffer.values.flatten(),
                self.rollout_buffer.returns.flatten(),
            )

            self.logger.record("train/entropy_loss", _np.mean(entropy_losses))
            self.logger.record("train/policy_gradient_loss", _np.mean(pg_losses))
            self.logger.record("train/value_loss", _np.mean(value_losses))
            self.logger.record("train/approx_kl", _np.mean(approx_kl_divs))
            self.logger.record("train/clip_fraction", _np.mean(clip_fractions))
            self.logger.record("train/loss", loss.item())
            self.logger.record("train/explained_variance", explained_var)
            if hasattr(self.policy, "log_std"):
                self.logger.record("train/std", _torch.exp(self.policy.log_std).mean().item())
            self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
            self.logger.record("train/clip_range", clip_range)
            # ---- V15 anchor telemetry (fires even on early KL stop, since
            #      accumulators are filled BEFORE the KL break in the loop) ----
            _a0m = float(_np.mean(a0_mean_batch)) if a0_mean_batch else float("nan")
            _a0s = float(_np.mean(a0_std_batch)) if a0_std_batch else float("nan")
            _anc = float(_np.mean(anchor_losses)) if anchor_losses else float("nan")
            if a0_mean_batch:
                self._a0_mean_hist.append(_a0m)
                self.logger.record("train/a0_mean_raw", _a0m)
            if a0_std_batch:
                self._a0_std_hist.append(_a0s)
                self.logger.record("train/a0_std_raw", _a0s)
            if anchor_losses:
                self.logger.record("train/anchor_loss", _anc)

            # ---- Critic/Advantage probe telemetry (Q1 & Q2) ----
            _adv_buy = float(_np.mean(adv_buy_batch)) if adv_buy_batch else float("nan")
            _adv_sell = float(_np.mean(adv_sell_batch)) if adv_sell_batch else float("nan")
            _adv_hold = float(_np.mean(adv_hold_batch)) if adv_hold_batch else float("nan")
            _v_buy = float(_np.mean(v_buy_batch)) if v_buy_batch else float("nan")
            _v_sell = float(_np.mean(v_sell_batch)) if v_sell_batch else float("nan")
            if adv_buy_batch:
                self.logger.record("diag/adv_BUY", _adv_buy)
                self.logger.record("diag/v_BUY", _v_buy)
            if adv_sell_batch:
                self.logger.record("diag/adv_SELL", _adv_sell)
                self.logger.record("diag/v_SELL", _v_sell)
            if adv_hold_batch:
                self.logger.record("diag/adv_HOLD", _adv_hold)
            self.logger.record("diag/n_BUY", n_buy_batch)
            self.logger.record("diag/n_SELL", n_sell_batch)
            self.logger.record("diag/n_HOLD", n_hold_batch)

            # ---- BRUTAL DEBUG PRINT (bypasses SB3 dump-table filtering) ----
            # Guarantees we SEE the anchor + critic probes even when the KL
            # early-stop truncates the update before a full progress dump.
            print(
                "[ANCHOR_DEBUG] upd=%d n_upd=%d a0_mean=%.4f a0_std=%.4f "
                "anchor=%.4f | adv_BUY=%.4f adv_SELL=%.4f adv_HOLD=%.4f | "
                "v_BUY=%.4f v_SELL=%.4f | nB=%d nS=%d nH=%d"
                % (
                    getattr(self, "_n_updates", -1), self._n_updates,
                    _a0m, _a0s, _anc,
                    _adv_buy, _adv_sell, _adv_hold,
                    _v_buy, _v_sell,
                    n_buy_batch, n_sell_batch, n_hold_batch,
                ),
                flush=True,
            )

            # ================================================================
            # Strict BTC uses actual execution labels at rollout end. The
            # historical 0.10 and tanh proxy does not describe this policy.
            if not getattr(self, "strict_btc", False):
                # V17 #2 REWARD-BY-ACTION AUDIT
                # Slice the rollout rewards by the executed a0 direction so we can
                # see WHICH action the reward actually pays. Answers the expert's
                # question "is HOLD the only non-negative action?".
                # ================================================================
                _rew_mean = _rew_med = _rew_std = float("nan")
                _rew_buy = _rew_sell = _rew_hold = float("nan")
                try:
                    _rew = _np.asarray(self.rollout_buffer.rewards).flatten()
                    _act = _np.asarray(self.rollout_buffer.actions)
                    _a0 = _act[:, 0].flatten() if _act.ndim > 1 else _act.flatten()
                    _n = min(len(_rew), len(_a0))
                    _rew, _a0 = _rew[:_n], _a0[:_n]
                    if _n > 0:
                        _rew_mean = float(_np.mean(_rew))
                        _rew_med = float(_np.median(_rew))
                        _rew_std = float(_np.std(_rew))
                        _buy_m = _a0 > 0.10
                        _sell_m = _a0 < -0.10
                        _hold_m = ~(_buy_m | _sell_m)
                        if _buy_m.any():
                            _rew_buy = float(_np.mean(_rew[_buy_m]))
                        if _sell_m.any():
                            _rew_sell = float(_np.mean(_rew[_sell_m]))
                        if _hold_m.any():
                            _rew_hold = float(_np.mean(_rew[_hold_m]))
                        self.logger.record("diag/reward_mean", _rew_mean)
                        self.logger.record("diag/reward_median", _rew_med)
                        self.logger.record("diag/reward_std", _rew_std)
                        self.logger.record("diag/reward_BUY", _rew_buy)
                        self.logger.record("diag/reward_SELL", _rew_sell)
                        self.logger.record("diag/reward_HOLD", _rew_hold)
                except Exception:
                    pass

                # ================================================================
                # V17 #4 MU-DISTRIBUTION STAGES
                # mu_pre -> tanh(mu) -> sampled. det_pct_{BUY,SELL} = fraction of
                # tanh(mu) crossing the 0.10 deadband (deterministic tradeability).
                # ================================================================
                _mu_pre_m = _mu_pre_s = _tanh_m = _samp_m = _samp_s = float("nan")
                _det_buy = _det_sell = float("nan")
                try:
                    if mu_pre_batch:
                        _mp = _torch.cat(mu_pre_batch).numpy()
                        _tm = _torch.cat(tanh_mu_batch).numpy()
                        _sp = _torch.cat(sampled_batch).numpy()
                        _mu_pre_m = float(_np.mean(_mp)); _mu_pre_s = float(_np.std(_mp))
                        _tanh_m = float(_np.mean(_tm))
                        _samp_m = float(_np.mean(_sp)); _samp_s = float(_np.std(_sp))
                        _det_buy = float(_np.mean(_tm > 0.10))
                        _det_sell = float(_np.mean(_tm < -0.10))
                        self.logger.record("diag/mu_pre_mean", _mu_pre_m)
                        self.logger.record("diag/mu_pre_std", _mu_pre_s)
                        self.logger.record("diag/tanh_mu_mean", _tanh_m)
                        self.logger.record("diag/sampled_mean", _samp_m)
                        self.logger.record("diag/sampled_std", _samp_s)
                        self.logger.record("diag/det_pct_BUY", _det_buy)
                        self.logger.record("diag/det_pct_SELL", _det_sell)
                except Exception:
                    pass

                print(
                    "[V17_MEASURE] rew(m=%.4f med=%.4f s=%.4f) rBUY=%.4f rSELL=%.4f "
                    "rHOLD=%.4f | mu_pre(m=%.4f s=%.4f) tanh=%.4f samp(m=%.4f s=%.4f) "
                    "| det%%BUY=%.3f det%%SELL=%.3f"
                    % (
                        _rew_mean, _rew_med, _rew_std, _rew_buy, _rew_sell, _rew_hold,
                        _mu_pre_m, _mu_pre_s, _tanh_m, _samp_m, _samp_s,
                        _det_buy, _det_sell,
                    ),
                    flush=True,
                )

            # ---- 2. Auxiliary next-return MSE gradient step (unchanged) -----
            # V15: skip entirely when coef==0 so the anchor diagnosis is not
            # confounded by a zero-scaled (but still executed) aux optimiser step.
            if getattr(self, "aux_loss_coef", 0.0) == 0.0:
                return
            try:
                fe = self.policy.features_extractor
                if not hasattr(fe, 'forward_predictor') or not hasattr(fe, '_last_aux_prediction'):
                    return  # feature extractor does not support auxiliary loss

                rollout = self.rollout_buffer
                batch_size = min(256, rollout.buffer_size * rollout.n_envs)
                for batch in rollout.get(batch_size):
                    obs = batch.observations
                    with _torch.enable_grad():
                        _, log_prob, entropy = self.policy.evaluate_actions(
                            obs, batch.actions
                        )
                    if fe._last_aux_prediction is None:
                        break
                    target = batch.returns[:, None] if batch.returns.dim() == 1 else batch.returns
                    target = target.to(
                        device=fe._last_aux_prediction.device,
                        dtype=fe._last_aux_prediction.dtype,
                    )
                    target_compressed = _torch.sign(target) * _torch.log1p(target.abs())
                    aux_loss = _F.mse_loss(fe._last_aux_prediction, target_compressed)
                    scaled_loss = aux_loss * self.aux_loss_coef
                    self.policy.optimizer.zero_grad()
                    scaled_loss.backward()
                    _torch.nn.utils.clip_grad_norm_(
                        self.policy.parameters(), self.max_grad_norm
                    )
                    self.policy.optimizer.step()
                    aux_val = aux_loss.item()
                    self._aux_loss_history.append(aux_val)
                    self.logger.record("train/auxiliary_loss", aux_val)
                    self.logger.record(
                        "train/aux_pred_mean",
                        fe._last_aux_prediction.detach().mean().item(),
                    )
                    break

            except Exception as e:
                if getattr(self, "strict_btc", False):
                    raise
                logger.debug(f"Auxiliary loss step skipped: {e}")

    WORLD_MODEL_PPO_AVAILABLE = True
except ImportError:
    WORLD_MODEL_PPO_AVAILABLE = False
