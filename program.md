# Autoresearch Strategy: Code-Modifying Architecture Exploration

## Goal
Push DCA-UNet validation Dice from ~92.6% to >95% on the 2D UCSF-PDGM dataset
by having the LLM modify model architecture and loss function code directly.

## Dataset Context
- 1485 PNG slices (256x256), patient-level 80/20 split
- Binary tumor segmentation (FLAIR + T1c dual-modality input)
- Class imbalance: tumors are typically small relative to brain volume
- Grade distribution: G2=168, G3=129, G4=1188 (heavily G4)
- Input shape: [B, 2, H, W] → Output shape: [B, 1, H, W]

## Baseline Architecture: DCA-UNet
- Dual-encoder (separate for FLAIR and T1c, each starts from 1 channel)
- CrossModalityAttentionFusion2D_BN at each encoder level + bottleneck
- Features: [64, 128, 256, 512] with 1024 bottleneck
- Standard U-Net decoder with skip connections (ConvTranspose2d upsampling)
- ~21M parameters
- Best baseline dice: ~0.9263

## CONSTRAINTS (do NOT violate these)
1. Model MUST accept [B, 2, H, W] input (channel 0=FLAIR, channel 1=T1c)
2. Model MUST output [B, 1, H, W] (single-channel logits)
3. MUST keep dual-encoder structure (separate processing of each modality)
4. MUST keep cross-modality fusion (the core DCA concept)
5. Only use PyTorch (torch, torch.nn, torch.nn.functional)
6. build_model(config) must exist and return the model
7. build_loss(config) and dice_score(pred, target) must exist in losses.py

## Exploration Phases (follow in order)

### Phase 1: Attention Mechanism Improvements (experiments 1-10)
Ideas to try:
- Add SE (Squeeze-and-Excitation) blocks after each encoder stage
- Add CBAM (Channel + Spatial attention) to decoder
- Add ECA (Efficient Channel Attention) as lightweight alternative to SE
- Improve cross-modality fusion: add multi-head attention instead of single
- Add positional encoding to fusion module

### Phase 2: Decoder Improvements (experiments 11-20)
Ideas to try:
- Attention gates on skip connections (focus on relevant features)
- Deep supervision (auxiliary loss at each decoder level)
- Feature Pyramid Network (FPN) style multi-scale output
- Dense connections in decoder (DenseUNet-style)
- Residual connections in DoubleConv blocks

### Phase 3: Loss Function Innovations (experiments 21-30)
Ideas to try:
- Boundary loss (distance-transform based, helps with edge accuracy)
- Region-aware focal loss (different weighting for tumor interior vs boundary)
- Lovász-Softmax loss (direct optimization of IoU)
- Combo loss with learned weights
- Topological loss (penalize topology errors)
- Deep supervision loss (weighted sum from multiple decoder levels)

### Phase 4: Training Tricks via Architecture (experiments 31-40)
Ideas to try:
- Stochastic depth / DropPath in encoder
- Anti-aliased downsampling (blur before pool)
- Learned upsampling instead of ConvTranspose2d
- Group Normalization instead of BatchNorm (better for small batches)
- Weight standardization on convolutions

### Phase 5: Advanced Fusion & Ensemble Ideas (experiments 41-50)
Ideas to try:
- Multi-head cross-attention fusion (4 heads instead of 1)
- Hierarchical fusion (fuse early + fuse late)
- Auxiliary classification head (predict tumor grade as regularizer)
- Feature recalibration at bottleneck
- Transformer-style self-attention at bottleneck (limited to small spatial dims)

## Rules for the LLM
1. Make ONE meaningful change per experiment
2. If dice improves → explore that direction further (variants, combinations)
3. If dice drops → revert and try something different
4. After 3 failures in one direction, move to next phase
5. Keep model size reasonable (<50M parameters) to avoid OOM
6. Prefer simple, well-understood improvements over exotic architectures
7. Always include clear comments in code explaining what changed and why
8. When combining successful changes, do it incrementally (don't add 5 things at once)
