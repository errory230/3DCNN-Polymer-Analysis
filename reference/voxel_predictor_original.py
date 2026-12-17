"""Original two-branch 3D CNN (VoxelPredictor), as first implemented for this project.

Kept for reference. The notebook notebooks/02_cnn_voxel_bank_training_rotation.ipynb contains a functionally
identical copy (disabled attention blocks and unused helpers removed) that is used for all reported experiments.

Note: the fully connected block contains consecutive Linear layers without a non-linearity in between (a ReLU
follows only the last Linear of each group) and no dropout is active (the Dropout line is commented out).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class VoxelPredictor(nn.Module):
    def __init__(self,
                 input_channels,
                 output_channels_cnn=8,
                 fc_hidden_dims=[64, 32],
                 voxel_max_dims=(25, 25, 50),
                 meta_info_dim=2):
        super(VoxelPredictor, self).__init__()

        self.input_channels = input_channels
        self.voxel_max_dims = voxel_max_dims
        self.meta_info_dim = meta_info_dim

        # --- CNN Feature Extractor ---
        # The output channels of the last CNN layer give the final number of CNN feature channels.
        self.final_cnn_channels = output_channels_cnn * 4

        self.cnn1_feat_extractor = nn.Sequential(
            nn.Conv3d(input_channels, output_channels_cnn, kernel_size=3, padding=1),
            nn.BatchNorm3d(output_channels_cnn),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2),

            nn.Conv3d(output_channels_cnn, output_channels_cnn * 2, kernel_size=3, padding=1),
            nn.BatchNorm3d(output_channels_cnn * 2),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2),

            nn.Conv3d(output_channels_cnn * 2, self.final_cnn_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(self.final_cnn_channels),
            nn.ReLU(),
        )

        self.cnn2_feat_extractor = nn.Sequential(
            nn.Conv3d(input_channels, output_channels_cnn, kernel_size=3, padding=1),
            nn.BatchNorm3d(output_channels_cnn),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2),

            nn.Conv3d(output_channels_cnn, output_channels_cnn * 2, kernel_size=3, padding=1),
            nn.BatchNorm3d(output_channels_cnn * 2),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2),

            nn.Conv3d(output_channels_cnn * 2, self.final_cnn_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(self.final_cnn_channels),
            nn.ReLU(),
        )

        # --- CNN feature attention layers (disabled; not used in the reported models) ---
        # These attention layers would be applied after each CNN feature extractor.
        # Channel attention: learns the importance of each feature channel
 #       self.channel_attention = nn.Sequential(
 #           nn.AdaptiveAvgPool3d(1), # (N, C, D, H, W) -> (N, C, 1, 1, 1)
 #           nn.Conv3d(self.final_cnn_channels, self.final_cnn_channels // 4, kernel_size=1), # reduce channels
 #           nn.ReLU(),
 #           nn.Conv3d(self.final_cnn_channels // 4, self.final_cnn_channels, kernel_size=1), # restore channels
 #           nn.Sigmoid()
 #       )

        # Spatial attention: learns the importance of each spatial position
 #       self.spatial_attention = nn.Sequential(
 #           # compress spatial information by average and max pooling (N, C, D, H, W) -> (N, 2, D, H, W)
 #           nn.Conv3d(2, 1, kernel_size=7, padding=3), # 2 channels -> 1 channel: (D, H, W) weight map
 #           nn.Sigmoid()
 #       )

        dummy_input = torch.rand(1, input_channels,
                                 voxel_max_dims[2], # D (Z)
                                 voxel_max_dims[1], # H (Y)
                                 voxel_max_dims[0]) # W (X)

        # Pass a dummy input through CNN1 to obtain the size of its flattened output.
        with torch.no_grad(): # no gradients needed
            dummy_output = self.cnn1_feat_extractor(dummy_input)
            cnn_output_flat_dim = dummy_output.view(dummy_output.size(0), -1).size(1)

        # --- input dimension of the fully connected block ---
#        max_x_dim = voxel_max_dims[0]
#        max_y_dim = voxel_max_dims[1]
#        max_z_dim = voxel_max_dims[2]

#        pooled_x = self._calculate_output_dim(max_x_dim, num_pools=2)
#        pooled_y = self._calculate_output_dim(max_y_dim, num_pools=2)
#        pooled_z = self._calculate_output_dim(max_z_dim, num_pools=2)

        # flattened CNN output size (single CNN)
        # Channel and spatial sizes are unchanged by attention, so the computation is the same.
#        cnn_output_flat_dim = self.final_cnn_channels * pooled_z * pooled_y * pooled_x
        self.fc_input_dim = (cnn_output_flat_dim * 2) + self.meta_info_dim

        # --- attention layer before the fully connected layers (disabled) ---
#        self.attention_scores = nn.Linear(self.fc_input_dim, self.fc_input_dim)

        # --- Fully Connected Layers ---
        fc_layers = []
        in_dim = self.fc_input_dim
        for h_dim in fc_hidden_dims:
            fc_layers.append(nn.Linear(in_dim, 128))
            fc_layers.append(nn.Linear(128, 128))
            fc_layers.append(nn.Linear(128, 128))
            fc_layers.append(nn.Linear(128, h_dim))
            fc_layers.append(nn.ReLU())
            #fc_layers.append(nn.Dropout(0.1))
            in_dim = h_dim

        fc_layers.append(nn.Linear(in_dim, 1))

        self.fc_layers = nn.Sequential(*fc_layers)

    def _calculate_output_dim(self, input_dim, num_pools):
        output_dim = input_dim
        for _ in range(num_pools):
            output_dim = (output_dim - 2) // 2 + 1
        return output_dim

    # helper that applies attention to CNN features (unused)
    def _apply_cnn_attention(self, feature_map):
        # Channel Attention
        # (N, C, D, H, W) -> (N, C, 1, 1, 1) weights
        channel_att = self.channel_attention(feature_map)
        feature_map = feature_map * channel_att # element-wise multiplication

        # Spatial Attention
        # (N, C, D, H, W) -> (N, 2, D, H, W) (concatenate AvgPool and MaxPool channels)
        avg_out = torch.mean(feature_map, dim=1, keepdim=True) # mean over channels
        max_out = torch.max(feature_map, dim=1, keepdim=True)[0] # max over channels
        spatial_input = torch.cat([avg_out, max_out], dim=1) # concatenate both results as channels

        # (N, 2, D, H, W) -> (N, 1, D, H, W) spatial weights
        spatial_att = self.spatial_attention(spatial_input)
        feature_map = feature_map * spatial_att # element-wise multiplication

        return feature_map, channel_att, spatial_att # return attended features and weights

    def forward(self, voxel1, voxel2, meta_info):
        # CNN Feature Extraction
        # attention weights for each CNN feature map could also be obtained here
        feat1_raw = self.cnn1_feat_extractor(voxel1)
        feat2_raw = self.cnn2_feat_extractor(voxel2)

        # apply CNN feature attention (disabled)
 #       feat1_attended, channel_att1, spatial_att1 = self._apply_cnn_attention(feat1_raw)
 #       feat2_attended, channel_att2, spatial_att2 = self._apply_cnn_attention(feat2_raw)

        # Flatten attended features
        feat1_flattened = feat1_raw.view(feat1_raw.size(0), -1)
        feat2_flattened = feat2_raw.view(feat2_raw.size(0), -1)

#        feat1_flattened = feat1_attended.view(feat1_attended.size(0), -1)
#        feat2_flattened = feat2_attended.view(feat2_attended.size(0), -1)

        # combine CNN features and meta information (repeat numbers)
        combined_features_cnn = torch.cat((feat1_flattened, feat2_flattened), dim=1)

        if meta_info.dtype != torch.float32:
            meta_info = meta_info.float()

        combined_features_final = torch.cat((combined_features_cnn, meta_info), dim=1)

        # --- attention before the fully connected layers (disabled) ---
#        fcn_attention_weights = torch.sigmoid(self.attention_scores(combined_features_final))
#        attended_features_fcn = combined_features_final * fcn_attention_weights

        # Pass through Fully Connected layers
#        output = self.fc_layers(attended_features_fcn)
        output = self.fc_layers(combined_features_final)
        return output
        # (variant that also returned the attention weights)
#        return output, fcn_attention_weights, \
#               (channel_att1, spatial_att1), (channel_att2, spatial_att2)