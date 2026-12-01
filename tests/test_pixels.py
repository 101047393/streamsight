"""The measured tests on pictures whose answers are known."""
import cv2
import numpy as np

from streamsight.pixels import judge


def button(colour, text=(255, 255, 255)):
    img = np.full((60, 200, 3), 250, np.uint8)
    cv2.rectangle(img, (10, 10), (190, 50), colour, -1)
    cv2.putText(img, "Save", (70, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, text, 2)
    return img


def test_greyed_against_before():
    blue, grey = button((47, 111, 222)), button((214, 216, 220), (154, 160, 166))
    assert judge("greyed", grey, blue)["holds"] is True
    assert judge("greyed", blue, blue)["holds"] is False


def test_a_frame_alone_is_not_content():
    empty = np.full((200, 320, 3), 250, np.uint8)
    cv2.rectangle(empty, (0, 0), (319, 199), (200, 200, 200), 1)  # only its border
    assert judge("content", empty)["holds"] is False and judge("blank", empty)["holds"] is True
    full = empty.copy()
    for i in range(30):
        cv2.circle(full, (20 + i * 10, 100 + (i * 37) % 80 - 40), 8, (40 + i * 6, 90, 200), -1)
    assert judge("content", full)["holds"] is True


def test_stopped_needs_motion_first():
    still = [np.full((60, 60, 3), 250, np.uint8)] * 8
    assert judge("stopped", still[-1], frames=still)["holds"] is False  # never moved: not "stopped"
    spinning = []
    for i in range(6):
        f = np.full((60, 60, 3), 250, np.uint8)
        cv2.ellipse(f, (30, 30), (22, 22), i * 45, 0, 90, (47, 111, 222), 5)
        spinning.append(f)
    done = spinning + [still[0]] * 5
    assert judge("stopped", done[-1], frames=done)["holds"] is True
    assert judge("moving", spinning[-1], frames=spinning)["holds"] is True


def test_overlay_darkens_round_the_dialog():
    page = np.full((720, 1280, 3), 240, np.uint8)
    dimmed = (page * 0.6).astype(np.uint8)
    box = (440, 260, 400, 200)
    cv2.rectangle(dimmed, box[:2], (box[0] + box[2], box[1] + box[3]), (255, 255, 255), -1)
    assert judge("overlay", dimmed[260:460, 440:840], None, None, None, dimmed, page, box)["holds"] is True
    assert judge("overlay", page[260:460, 440:840], None, None, None, page, page, box)["holds"] is False
