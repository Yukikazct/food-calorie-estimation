"""Image preprocessing shared by DFood-TJ experiments."""

import cv2
import numpy as np

COLORS = (np.array([85, 105, 115]), np.array([125, 255, 255]))


def possible_lcd(rgb):
    hsv = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2HSV)
    selected = cv2.inRange(hsv, *COLORS)
    selected = cv2.morphologyEx(selected, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    shapes, _ = cv2.findContours(selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    marked = np.zeros(selected.shape, np.uint8)
    for shape in shapes:
        center, sides, angle = cv2.minAreaRect(shape)
        short, long = sorted(sides)
        if (short >= 12 and .0003 * selected.size < short * long < .9 * selected.size
                and 1.75 < long / short < 2.55 and cv2.contourArea(shape) >= .6 * short * long):
            polygon = cv2.boxPoints((center, (sides[0] * 1.26, sides[1] * 1.26), angle))
            cv2.fillConvexPoly(marked, np.rint(polygon).astype(np.int32), 1)
    return marked.astype(bool)
