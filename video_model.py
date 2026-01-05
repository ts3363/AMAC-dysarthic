import torch
import torch.nn as nn

class LipNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            # Added BatchNorm to stabilize training
            nn.Conv3d(1, 32, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2)),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),

            nn.Conv3d(32, 64, kernel_size=(3, 5, 5), stride=(1, 1, 1), padding=(1, 2, 2)),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),

            nn.Conv3d(64, 96, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=1),
            nn.BatchNorm3d(96),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2))
        )

        # Dropout is essential to stop overfitting at epoch 20
        self.dropout = nn.Dropout(0.5)
        
        # Reduced input size to LSTM by using more pooling or lower channel counts
        # Adjust 'input_size' based on your specific H/W input (e.g., 64x64 or 128x128)
        self.rnn = nn.LSTM(96 * 4 * 4, 256, bidirectional=True, batch_first=True)
        
        # Ensure this matches your character mapping (e.g., 30 if using the audio mapping)
        self.fc = nn.Linear(512, 30) 

    def forward(self, x):
        # x: [B, T, 1, H, W]
        x = x.permute(0, 2, 1, 3, 4)      # → [B,1,T,H,W]
        x = self.conv(x)

        b, c, t, h, w = x.size()
        x = x.permute(0, 2, 1, 3, 4).contiguous().view(b, t, -1)
        
        x = self.dropout(x)
        x, _ = self.rnn(x)
        x = self.dropout(x)
        
        return self.fc(x)