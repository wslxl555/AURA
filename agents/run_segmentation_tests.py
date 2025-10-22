#!/usr/bin/env python3
"""
Simple runner script for the segmentation and detection tool tests
"""
import sys
import os

# Add the parent directory to the path to ensure imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import and run the tests
from agents.test_segmentation_detection_tools import main

if __name__ == "__main__":
    print("Starting AURA Agent Segmentation and Detection Tool Tests...")
    print("="*60)
    print("This test suite will evaluate the AURA agent's routing capabilities for:")
    print("- MedSAM segmentation (segment_with_medsam)")
    print("- TorchXRayVision pathology detection (detect_pathologies)")  
    print("- PSPNet anatomical segmentation (get_anatomical_mask)")
    print("="*60)
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTests interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nTest execution failed: {e}")
        sys.exit(1)
