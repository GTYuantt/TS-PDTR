# ------------------------------------------------------------------------
# TS-PDTR
# Copyright (c) 2024. All Rights Reserved.
# ------------------------------------------------------------------------

# Import registry first to avoid circular imports
from .registry import MODULE_BUILD_FUNCS, build_model, build_criterion, build_postprocessors

# Import core model components
from .ts_pdtr import build_ts_pdtr, TS_PDTR
from .two_stream_backbone import build_two_stream_backbone, TwoStreamBackbone, RGBBackbone, FlowSwinTransformerBackbone
from .flow_fusion_encoder import FlowFusionEncoder, FlowFusionEncoderLayer, FlowCrossAttention
from .detail_aware_conv import DetailAwareConv, DAConv, CentralDifferenceConv, AngularDifferenceConv, HorizontalDifferenceConv, VerticalDifferenceConv
from .detail_guided_attention import DetailGuidedAttention, MultiScaleDetailGuidedAttention
from .swin_transformer import build_swin_transformer, build_swin_transformer_flow, SwinTransformer, FlowSwinTransformer
from .deformable_transformer import build_deformable_transformer, DeformableTransformer, DeformableTransformerDecoder, DeformableTransformerDecoderLayer
from .matcher import build_matcher, HungarianMatcher
from .utils import sigmoid_focal_loss, MLP, _get_activation_fn, gen_encoder_output_proposals, gen_sineembed_for_position
from .dn_components import prepare_for_cdn, dn_post_process
from .position_encoding import build_position_encoding, PositionEmbeddingSine, PositionEmbeddingLearned
from .attention import MSDeformAttn, DeformableAttention
from .transformer_deformable import TransformerEncoder, TransformerEncoderLayer, TransformerDecoder, TransformerDecoderLayer

__all__ = [
    # Registry
    'MODULE_BUILD_FUNCS',
    'build_model',
    'build_criterion',
    'build_postprocessors',

    # Main model
    'build_ts_pdtr',
    'TS_PDTR',

    # Backbone components
    'build_two_stream_backbone',
    'TwoStreamBackbone',
    'RGBBackbone',
    'FlowSwinTransformerBackbone',

    # Flow fusion
    'FlowFusionEncoder',
    'FlowFusionEncoderLayer',
    'FlowCrossAttention',

    # Detail enhancement
    'DetailAwareConv',
    'DAConv',
    'CentralDifferenceConv',
    'AngularDifferenceConv',
    'HorizontalDifferenceConv',
    'VerticalDifferenceConv',
    'DetailGuidedAttention',
    'MultiScaleDetailGuidedAttention',

    # Transformers
    'build_deformable_transformer',
    'DeformableTransformer',
    'DeformableTransformerDecoder',
    'DeformableTransformerDecoderLayer',
    'TransformerEncoder',
    'TransformerEncoderLayer',
    'TransformerDecoder',
    'TransformerDecoderLayer',

    # Swin Transformer
    'build_swin_transformer',
    'build_swin_transformer_flow',
    'SwinTransformer',
    'FlowSwinTransformer',

    # Other components
    'build_matcher',
    'HungarianMatcher',
    'build_position_encoding',
    'PositionEmbeddingSine',
    'PositionEmbeddingLearned',
    'MSDeformAttn',
    'DeformableAttention',
    'sigmoid_focal_loss',
    'MLP',
    '_get_activation_fn',
    'gen_encoder_output_proposals',
    'gen_sineembed_for_position',
    'prepare_for_cdn',
    'dn_post_process'
]