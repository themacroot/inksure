#!/bin/bash
# Quick start script to train the Siamese Network
# This will train the model properly so it can discriminate between different signatures

echo "================================================================================================"
echo "SIAMESE NETWORK TRAINING - QUICK START"
echo "================================================================================================"
echo ""
echo "This script will train the model for 100 epochs to fix the high similarity issue."
echo "Current issue: Model shows 0.91+ similarity for different people (undertrained)"
echo "After training: Model should show <0.7 similarity for different people"
echo ""
echo "Dataset: data/signatures/train (37,488 pairs)"
echo "Validation: data/signatures/val"
echo "Output: models/weights/best_model.pth"
echo ""
echo "Estimated time: 2-4 hours on GPU, 8-12 hours on CPU"
echo "================================================================================================"
echo ""

# Check if data exists
if [ ! -d "data/signatures/train" ]; then
    echo "❌ ERROR: Training data not found at data/signatures/train"
    echo "Please organize your data first."
    exit 1
fi

# Create weights directory
mkdir -p models/weights

# Check CUDA availability
python -c "import torch; print(f'Using device: {\"CUDA (GPU)\" if torch.cuda.is_available() else \"CPU\"}')"
echo ""

# Ask for confirmation
read -p "Start training? (y/n): " -n 1 -r
echo ""

if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Training cancelled."
    exit 0
fi

echo ""
echo "================================================================================================"
echo "STARTING TRAINING..."
echo "================================================================================================"
echo ""
echo "You can monitor progress in another terminal with:"
echo "  tail -f logs/signature_verification.log"
echo ""
echo "Press Ctrl+C to stop training (model will be saved)"
echo "================================================================================================"
echo ""

# Run training
python app/models/train.py \
    --data-dir data/signatures/train \
    --val-dir data/signatures/val \
    --epochs 100 \
    --batch-size 256 \
    --learning-rate 0.0001 \
    --save-path models/weights/best_model.pth \
    --early-stop-patience 15 \
    --use-amp \
    --num-workers 12

EXIT_CODE=$?

echo ""
echo "================================================================================================"
echo "TRAINING COMPLETE"
echo "================================================================================================"
echo ""

if [ $EXIT_CODE -eq 0 ]; then
    echo "✓ Training finished successfully!"
    echo ""
    echo "Next steps:"
    echo "  1. Run discrimination test:"
    echo "     python test_model_discrimination.py"
    echo ""
    echo "  2. Update config to use new model:"
    echo "     Edit config/config.yaml - model.model_path: 'models/weights/best_model.pth'"
    echo ""
    echo "  3. Restart API and test verification"
    echo ""
else
    echo "⚠ Training stopped with exit code: $EXIT_CODE"
    echo ""
    echo "Check logs for details:"
    echo "  cat logs/signature_verification.log"
    echo ""
fi

echo "================================================================================================"

