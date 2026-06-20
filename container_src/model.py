from __future__ import annotations

from pickle import Unpickler, dump, load
from typing import Any, Literal

import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from src.app_types import ImageArray, ImageInput
from src.image_manipulate_utils import image_to_characters


class ForestUnpickler(Unpickler):
    """Custom unpickler to handle module context changes for the Forest class"""

    def find_class(self, module: str, name: str) -> Any:
        # Redirect __main__.Forest to src.model.Forest
        if module == '__main__' and name == 'Forest':
            module = 'src.model'
        return super().find_class(module, name)


def _tok_to_index(v: str) -> int:
    array2index: dict[str, int] = {
        ',': 10,
        '/': 11,
    }
    res = array2index.get(v)
    if res is not None:
        return res
    return int(v)


def _index_to_tok(v: int) -> str:
    index2array: dict[int, str] = {
        10: ',',
        11: '/',
    }
    res = index2array.get(v)
    if res is not None:
        return res
    return str(v)


class Forest:
    forest: RandomForestClassifier
    target_width: int
    target_height: int
    threshold: int

    def __init__(
        self,
        n_estimators: int = 100,
        target_width: int = 48,
        target_height: int = 48,
        threshold: int = 200,
    ):
        self.forest = RandomForestClassifier(n_estimators=n_estimators)
        self.target_width = target_width
        self.target_height = target_height
        self.threshold = threshold

    def process_image(self, X: ImageInput) -> ImageArray:
        if isinstance(X, Image.Image):
            input_img = X.convert('RGB')
        else:
            input_img = X
        img = np.array(input_img, dtype=np.uint8)
        a = image_to_characters(img, self.target_width, self.target_height, self.threshold)
        return a.reshape(a.shape[0], -1)

    def fit(self, X: ImageArray, Y: str) -> None:
        self.forest.fit(X, [_tok_to_index(y) for y in Y])

    def eval(self, X: ImageArray, Y: str) -> float:
        return float(self.forest.score(X, [_tok_to_index(y) for y in Y]))

    def predict(self, X: Image.Image) -> str:
        characters = self.process_image(X)
        indices = self.forest.predict(characters)
        return ''.join([_index_to_tok(i) for i in indices])

    @classmethod
    def load(cls, path: str) -> Forest:
        with open(path, 'rb') as f:
            unpickler = ForestUnpickler(f)
            return unpickler.load()

    def save(self, path: str):
        with open(path, 'wb') as f:
            dump(self, f)


if __name__ == '__main__':
    forest = Forest()
    data: dict[Literal['labels', 'images'], list[Any]] = load(open('data2.pkl', 'rb'))  # type: ignore[misc]
    data1: dict[Literal['labels', 'images'], list[Any]] = load(open('data1.pkl', 'rb'))  # type: ignore[misc]
    images: list[ImageArray] = list(data['images'])
    images.extend(data1['images'])
    labels: list[str] = data['labels']
    labels.extend(data1['labels'])
    characters = np.concatenate([forest.process_image(img) for img in images])
    character_labels = ''.join([c for y in labels for c in y])
    X_train, X_test, y_train, y_test = train_test_split(
        characters, character_labels, test_size=0.2, random_state=42
    )
    # Cast to proper types since train_test_split returns Any
    X_train_array = np.array(X_train, dtype=np.uint8)
    X_test_array = np.array(X_test, dtype=np.uint8)
    y_train_str = str(y_train)
    y_test_str = str(y_test)
    forest.fit(X_train_array, y_train_str)
    print(forest.eval(X_test_array, y_test_str))
    forest.save('decision_forest.pkl')
