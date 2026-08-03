"""
Environment smoke tests for Plant Disease Detection System.
"""

import pytest


def test_imports():
    """Test that core dependencies can be imported successfully."""
    import numpy as np
    import pandas as pd
    import cv2
    import PIL
    import sklearn
    import matplotlib
    import streamlit

    assert np is not None
    assert pd is not None
    assert cv2 is not None
    assert PIL is not None
    assert sklearn is not None
    assert matplotlib is not None
    assert streamlit is not None


def test_tensorflow_import_and_session():
    """Test TensorFlow import and basic tensor operations."""
    import tensorflow as tf

    assert tf.__version__ is not None

    # Test basic tensor creation and addition
    a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    b = tf.constant([[5.0, 6.0], [7.0, 8.0]])
    c = a + b

    assert c.shape == (2, 2)
    assert float(c[0, 0]) == 6.0


def test_project_structure():
    """Test that project packages under src exist and are importable."""
    import src
    import src.preprocessing
    import src.model
    import src.train
    import src.evaluate
    import src.predict

    assert src is not None
    assert src.preprocessing is not None
    assert src.model is not None
    assert src.train is not None
    assert src.evaluate is not None
    assert src.predict is not None
