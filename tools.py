"""tools.py - turns the photos of our handwritten digits into one table.

Every photo in data/photos/ is one page: ten 0s in the first line, ten 1s in the second, and so on up to the 9s.
The file name is the name of the person who wrote it (antoni.jpeg -> Antoni).
Use plain white paper, otherwise the lines on the paper get mixed up with the digits.

The network from class was trained on tiny 8x8 digits with values from 0 to 16,
so here we make our digits look exactly the same.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage

PIXELS = [f"p{i}" for i in range(64)]       # column names p0 ... p63, same as in class
PHOTO_WIDTH = 1200                          # all photos get resized to this width first


def photo_to_ink(photo):
    """Finds where the ink is. True = ink, False = paper."""
    photo = ImageOps.exif_transpose(photo)                  # phones sometimes save photos sideways
    photo = photo.convert("L")                              # gray, so one number per pixel
    height = int(photo.height * PHOTO_WIDTH / photo.width)
    photo = photo.resize((PHOTO_WIDTH, height))
    paper = photo.filter(ImageFilter.GaussianBlur(20))      # blurring removes the digits, so we get the paper colour
    darker = np.array(paper).astype(int) - np.array(photo).astype(int)
    return darker > 40                                      # a lot darker than the paper around it = ink (works in shadows too)


def straighten(ink):
    """Rotates the page a bit so the lines of digits are straight."""
    picture = Image.fromarray(ink.astype(np.uint8) * 255)
    best_angle, best_score = 0, 0
    for angle in np.arange(-10, 10.5, 0.5):                 # we just try every angle from -10 to 10
        turned = np.array(picture.rotate(angle)) > 127
        score = turned.sum(axis=1).var()                    # when lines are straight, rows are either full of ink or empty
        if score > best_score:
            best_angle, best_score = angle, score
    return np.array(picture.rotate(best_angle)) > 127


def find_digits(ink):
    """Finds every digit and returns a box (top, bottom, left, right) for each one."""
    joined = ndimage.binary_dilation(ink, iterations=5)     # thicker lines, so a 5 with a separate top line stays one piece
    groups, count = ndimage.label(joined)                   # every group of touching ink gets its own number
    height, width = ink.shape
    boxes = []
    for top_bottom, left_right in ndimage.find_objects(groups):
        top, bottom, left, right = top_bottom.start, top_bottom.stop, left_right.start, left_right.stop
        if top > 0 and left > 0 and bottom < height and right < width:     # things touching the edge are shadows, not digits
            boxes.append((top, bottom, left, right))

    typical = np.median([size(box) for box in boxes])                       # how big a normal digit is
    digits = [box for box in boxes if size(box) > typical / 3]
    pieces = [box for box in boxes if typical / 20 < size(box) <= typical / 3]   # too small to be a digit, e.g. the top of a 5
    for piece in pieces:                                                    # stick each piece to the nearest digit
        closest = min(digits, key=lambda digit: distance(piece, digit))
        digits[digits.index(closest)] = (min(piece[0], closest[0]), max(piece[1], closest[1]),
                                         min(piece[2], closest[2]), max(piece[3], closest[3]))
    return digits                                                           # really tiny dots just get ignored


def size(box):
    """Area of a box."""
    return (box[1] - box[0]) * (box[3] - box[2])


def distance(box1, box2):
    """Distance between the middles of two boxes."""
    up_down = (box1[0] + box1[1]) / 2 - (box2[0] + box2[1]) / 2
    left_right = (box1[2] + box1[3]) / 2 - (box2[2] + box2[3]) / 2
    return (up_down ** 2 + left_right ** 2) ** 0.5


def sort_digits(boxes):
    """Puts the digits in reading order: 10 lines, each one left to right."""
    boxes = sorted(boxes, key=lambda box: box[0] + box[1])          # top to bottom first
    lines = []
    for start in range(0, len(boxes), 10):                          # each page has 10 digits per line
        line = boxes[start:start + 10]
        lines.append(sorted(line, key=lambda box: box[2]))          # then left to right
    return lines


def to_8x8(digit_ink):
    """Turns one digit into 64 numbers from 0 to 16, the same way the class digits were made."""
    digit_ink = ndimage.binary_dilation(digit_ink, iterations=3)    # pen lines are thin, the class digits are thicker
    picture = Image.fromarray(digit_ink.astype(np.uint8) * 255)
    small = ImageOps.pad(picture, (32, 32))                         # digit in the middle of a 32x32 square
    small = np.array(small) > 127
    blocks = small.reshape(8, 4, 8, 4).sum(axis=(1, 3))             # 8x8 blocks of 4x4 pixels, count the ink in each (0-16)
    return blocks.reshape(64)


def read_page(path):
    """Reads one photo and returns a table with its 100 digits."""
    ink = straighten(photo_to_ink(Image.open(path)))
    boxes = find_digits(ink)
    if len(boxes) != 100:
        print(f"WARNING {path.name}: found {len(boxes)} digits, not 100 - check the photo")
    rows = []
    for line_number, line in enumerate(sort_digits(boxes)):         # the first line is the 0s, the second the 1s...
        for place, (top, bottom, left, right) in enumerate(line):
            pixels = to_8x8(ink[top:bottom, left:right])
            rows.append(list(pixels) + [line_number, path.stem, place + 1])
    return pd.DataFrame(rows, columns=PIXELS + ["digit", "writer", "place"])


def load_data():
    """Reads all our photos. Returns one table with the 64 pixels, the digit, the writer and the place in the line."""
    pages = []
    for path in sorted(Path("data/photos").iterdir()):
        if path.suffix.lower() in [".jpg", ".jpeg", ".png"]:        # skip the README in that folder
            pages.append(read_page(path))
    data = pd.concat(pages, ignore_index=True)
    data["writer"] = data["writer"].str.capitalize()
    return data


def read_one_digit(photo):
    """Used for "Try it yourself" on the website: a photo of one digit -> 64 numbers."""
    ink = photo_to_ink(photo)
    boxes = find_digits(ink)
    if len(boxes) == 0:
        return None
    top, bottom, left, right = max(boxes, key=size)                 # if there's more than one thing, take the biggest
    return to_8x8(ink[top:bottom, left:right])
