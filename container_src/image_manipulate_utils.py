import os
from typing import cast

import cv2
import numpy as np
from PIL import Image

from .app_types import Box, CharacterData, CharacterList, ImageArray, ScoredCharacterList


def filter_rgb_color_range(
    img: ImageArray, p0: tuple[int, int, int], p1: tuple[int, int, int]
) -> ImageArray:
    masks = [(img >= p0[i]) & (img <= p1[i]) for i in range(3)]
    return cast(ImageArray, np.all(masks, axis=0))


def find_structure_points(arr: ImageArray, x0: int, y0: int) -> list[tuple[int, int]]:
    # NOTE: does modify arr in place
    structure_points: list[tuple[int, int]] = []
    fringe = [(x0, y0)]
    while len(fringe):
        (x, y) = fringe.pop()
        if arr[x, y]:
            arr[x, y] = False
            structure_points.append((x, y))
            new_x_vals = [x - 1, x, x + 1]
            new_y_vals = [y - 1, y, y + 1]
            for new_x in new_x_vals:
                if new_x < 0 or new_x >= arr.shape[0]:
                    continue
                for new_y in new_y_vals:
                    if new_y < 0 or new_y >= arr.shape[1]:
                        continue
                    if arr[new_x, new_y]:
                        fringe.append((new_x, new_y))
    return structure_points


def points_to_binary_image(points: list[tuple[int, int]]) -> CharacterData:
    x0 = min(points, key=lambda p: p[0])[0]
    y0 = min(points, key=lambda p: p[1])[1]
    x1 = max(points, key=lambda p: p[0])[0]
    y1 = max(points, key=lambda p: p[1])[1]
    image_position = Box(left=x0, top=y0, width=x1 - x0 + 1, height=y1 - y0 + 1)
    image = np.zeros((x1 - x0 + 1, y1 - y0 + 1), dtype=np.uint8)
    for x, y in points:
        image[x - x0, y - y0] = 1
    return image_position, image


def find_connected_disjoint_structures(arr: ImageArray) -> CharacterList:
    structures: CharacterList = []
    for x in range(arr.shape[0]):
        for y in range(arr.shape[1]):
            if arr[x, y]:
                points = find_structure_points(arr, x, y)
                structures.append(points_to_binary_image(points))
    return structures


def pad_combine(images: list[ImageArray]) -> ImageArray:
    shape: tuple[int, int] = (max([i.shape[0] for i in images]), max([i.shape[1] for i in images]))
    return np.stack(
        [
            np.pad(img, ((0, shape[0] - img.shape[0]), (0, shape[1] - img.shape[1])))
            for img in images
        ]
    )


def rescale_pad_image(
    target_width: int, target_height: int, characters: CharacterList
) -> ScoredCharacterList:
    """
    Rescales based on largest character width (recall images are transposed).
    """
    max_character_size = max(character[0].width for character in characters)
    scaleX = target_width / max_character_size
    scaleY = min(scaleX, target_height / max(character[0].height for character in characters))
    updated_characters: ScoredCharacterList = []
    for b, c in characters:
        xpos = float(b[1])
        c_resized = cv2.resize(c.astype(float), (0, 0), fx=scaleX, fy=scaleY).round().astype(bool)
        c_padded = np.pad(
            c_resized,
            ((0, target_width - c_resized.shape[0]), (0, target_height - c_resized.shape[1])),
            mode='constant',
            constant_values=0,
        )
        updated_characters.append((xpos, cast(ImageArray, c_padded)))
    return updated_characters
    # rescaled_padded_characters = [cv2.copyMakeBorder(character, 0, 0, 0, 0, cv2.BORDER_REPLICATE) for character in rescaled_characters]


def to_grayscale(img: ImageArray) -> ImageArray:
    return cast(ImageArray, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))


def filter_strange_characters(
    entries: CharacterList,
) -> CharacterList:
    average_width = sum(entry[0].width for entry in entries) / len(entries)
    average_height = sum(entry[0].height for entry in entries) / len(entries)
    for entry in entries:
        if entry[0].width > average_width * 2 or entry[0].height > average_height * 2:
            entries.remove(entry)
    return entries


def image_to_characters(
    image: ImageArray, target_width: int, target_height: int, threshold: int = 200
) -> ImageArray:
    binary_image = (to_grayscale(image) >= threshold).astype(np.uint8)
    entries = find_connected_disjoint_structures(binary_image)
    entries = filter_strange_characters(entries)
    # for entry in entries:
    #   display(Image.fromarray(entry[1]))
    # performing scaling and padding
    rescaled_entries = rescale_pad_image(target_width, target_height, entries)
    rescaled_entries.sort(key=lambda x: x[0])
    return np.stack([character[1] for character in rescaled_entries])


def cluster_images(
    images: list[ImageArray], num_clusters: int
) -> np.ndarray[tuple[int], np.dtype[np.intp]]:
    # assert len(images) >= num_clusters
    combined = pad_combine(images).reshape(len(images), -1)
    from sklearn.cluster import KMeans

    cluster_algorithm = KMeans(n_clusters=num_clusters, max_iter=1000, tol=1e-5)
    return cluster_algorithm.fit_predict(combined)


if __name__ == '__main__':
    from zipfile import ZipFile

    split_images: list[ImageArray] = []
    if not os.path.exists('edges'):
        os.mkdir('edges')
    with ZipFile('images.zip', 'r') as F:
        # for name in [F.namelist()[-1]]:
        for name in F.namelist():
            if name.endswith('.png'):
                image: ImageArray = np.array(
                    Image.open(F.open(name)).convert('RGB'), dtype=np.uint8
                )
                image = filter_rgb_color_range(image, (160, 154, 157), (255, 255, 255))
                # image[image > 0] = 255
                # cv2.imwrite(f'edges/{name.split("/")[-1]}', image)
                image = np.all(image != 0, -1)
                Image.fromarray(image).save(f'edges/{name.split("/")[-1]}')
                # image = cv2.Canny(image, 100, 200)
                for symbol in find_connected_disjoint_structures(image):
                    split_images.append(symbol[1])
    labels = cluster_images(split_images, 20)  # 10 numerals, plus commas
    if not os.path.exists('processed_images'):
        os.mkdir('processed_images')
    for i in range(20):
        if not os.path.exists(f'processed_images/{i}'):
            os.mkdir(f'processed_images/{i}')
    for idx, (x, y) in enumerate(zip(labels, split_images)):
        Image.fromarray(y).save(f'processed_images/{x}/{idx}.png')
