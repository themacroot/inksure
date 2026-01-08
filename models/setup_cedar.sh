#!/bin/bash
# Quick setup script for CEDAR signature directories

echo "=================================================="
echo "CEDAR Signature Directory Setup"
echo "=================================================="
echo ""

cd /home/sib/Projects/SigNet

# Create directories
echo "Creating directories..."
mkdir -p resources/signatures/full_org
mkdir -p resources/signatures/full_forg

echo "✓ Created: resources/signatures/full_org/"
echo "✓ Created: resources/signatures/full_forg/"
echo ""

# Check if directories exist
if [ -d "resources/signatures/full_org" ] && [ -d "resources/signatures/full_forg" ]; then
    echo "✓ Directory structure is ready!"
else
    echo "✗ Error creating directories"
    exit 1
fi

echo ""
echo "=================================================="
echo "Next Steps:"
echo "=================================================="
echo ""
echo "1. Copy your CEDAR genuine signatures (original_*.png) to:"
echo "   resources/signatures/full_org/"
echo ""
echo "2. Copy your CEDAR forged signatures (forgeries_*.png) to:"
echo "   resources/signatures/full_forg/"
echo ""
echo "3. Verify files are in place:"
echo "   ls resources/signatures/full_org/ | head"
echo "   ls resources/signatures/full_forg/ | head"
echo ""
echo "4. Run the organizer:"
echo "   python models/data_organizer.py"
echo ""
echo "=================================================="

