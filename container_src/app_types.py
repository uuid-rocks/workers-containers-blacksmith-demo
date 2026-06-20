"""Type definitions for the st-classifier project."""

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from PIL import Image

# Type aliases for commonly used types
ImageArray = NDArray[np.uint8]
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int32]

# Union types for input
ImageInput = Image.Image | ImageArray


# Box type for bounding boxes
class Box(NamedTuple):
    left: int
    top: int
    width: int
    height: int


# Character detection types
CharacterData = tuple[Box, ImageArray]
CharacterList = list[CharacterData]
ScoredCharacter = tuple[float, ImageArray]
ScoredCharacterList = list[ScoredCharacter]
