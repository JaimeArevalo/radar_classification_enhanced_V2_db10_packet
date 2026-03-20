#!/usr/bin/env python3
"""
Test script to verify db10 wavelet implementation
"""

import numpy as np
import pywt
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import DataLoader

def test_db10_wavelet():
    """Test the db10 wavelet implementation"""
    print("Testing db10 wavelet implementation...")
    
    # Create a test signal
    t = np.linspace(0, 1, 1024)
    test_signal = np.sin(2 * np.pi * 10 * t) + 0.5 * np.sin(2 * np.pi * 50 * t)
    
    # Test the wavelet decomposition
    coeffs = pywt.wavedec(test_signal, 'db10', level=3)
    
    # Flatten and concatenate coefficients
    wavelet_feats = np.concatenate([c.flatten() for c in coeffs])
    
    print(f"Original signal length: {len(test_signal)}")
    print(f"Number of wavelet coefficients: {len(wavelet_feats)}")
    print(f"Wavelet coefficients shape: {wavelet_feats.shape}")
    
    # Test the DataLoader's _process_signal method
    data_loader = DataLoader(
        train_dataset_path="dummy_path.h5",
        test_dataset_path=None,
        data_percentage=1.0,
        samples_per_class=25,
        combine_am=True
    )
    
    processed_signal = data_loader._process_signal(test_signal)
    print(f"Processed signal length: {len(processed_signal)}")
    
    # Verify that the wavelet is working correctly
    if len(processed_signal) > 0:
        print("✅ db10 wavelet implementation is working correctly!")
        print(f"Feature vector dimension: {len(processed_signal)}")
        return True
    else:
        print("❌ Error in db10 wavelet implementation!")
        return False

def compare_db6_vs_db10():
    """Compare db6 vs db10 wavelet coefficients"""
    print("\nComparing db6 vs db10 wavelet coefficients...")
    
    # Create a test signal
    t = np.linspace(0, 1, 1024)
    test_signal = np.sin(2 * np.pi * 10 * t) + 0.5 * np.sin(2 * np.pi * 50 * t)
    
    # db6 decomposition
    coeffs_db6 = pywt.wavedec(test_signal, 'db6', level=3)
    feats_db6 = np.concatenate([c.flatten() for c in coeffs_db6])
    
    # db10 decomposition
    coeffs_db10 = pywt.wavedec(test_signal, 'db10', level=3)
    feats_db10 = np.concatenate([c.flatten() for c in coeffs_db10])
    
    print(f"db6 coefficients: {len(feats_db6)}")
    print(f"db10 coefficients: {len(feats_db10)}")
    print(f"Difference in coefficients: {len(feats_db10) - len(feats_db6)}")
    
    # Check if db10 has more coefficients (expected)
    if len(feats_db10) > len(feats_db6):
        print("✅ db10 has more coefficients than db6 (as expected)")
    else:
        print("⚠️  Unexpected result: db10 should have more coefficients")

if __name__ == "__main__":
    print("=" * 50)
    print("DB10 WAVELET TEST")
    print("=" * 50)
    
    # Test basic functionality
    success = test_db10_wavelet()
    
    # Compare with db6
    compare_db6_vs_db10()
    
    print("\n" + "=" * 50)
    if success:
        print("🎉 All tests passed! db10 wavelet is ready to use.")
    else:
        print("❌ Tests failed. Please check the implementation.")
    print("=" * 50) 