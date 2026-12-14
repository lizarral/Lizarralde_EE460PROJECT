"""
All of the separated interface-related classes and functions are here
"""

# import necessary libraries
import cv2 # computer vision library 4 image processing
import numpy as np

# names for the different windows
FRAME_WINDOW = 'Webcam'
CROP_WINDOW = 'CNN crop preview'

# function responsible for calculating the hand-placement area
def crop_bounds(frame_width, frame_height):
    # returns borders of a square slightly shifted right (will be used for hand placement)
    side = max(1, int(min(frame_width, frame_height) * 0.55))  # takes up 55% of shortest dim
    left = (frame_width - side) // 2 + int(frame_width * 0.15) # shifts square by 15%
    left = max(0, min(left, frame_width - side))
    top = (frame_height - side) // 2
    return left, top, left + side, top + side # centers it vertically

# draws the blue dots (aka landmarks) associated with the normalized crop coordinates
def draw_landmarks(frame, preview, landmarks, bounds):
    left, top, right, bottom = bounds
    preview_height, preview_width = preview.shape[:2]

    for x, y in landmarks:
        # process each of my 21 predicted hand points
        if not np.isfinite([x, y]).all():
            continue
        # if coordinate invalid, skip a point!
        if 0 <= x < 1 and 0 <= y < 1:
            cv2.circle(
                preview,
                (int(x * preview_width), int(y * preview_height)),
                2, (0, 255, 0), -1,
            )
            cv2.circle(
                frame,
                (left + int(x * (right - left)),
                 top + int(y * (bottom - top))),
                3, (0, 255, 0), -1,
            )

# draws the calculated square and adds prediction text
def draw_status(frame, gesture, audio_status, bounds):
    left, top, right, bottom = bounds
    # draw square
    cv2.rectangle(
        frame, (left, top), (right - 1, bottom - 1), (147, 20, 255), 2,
    )
    # gesture prediction
    cv2.putText(
        frame, f'prediction: {gesture}', (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 0.95, (147, 20, 255), 2,
    )
    # display playback speed and whether low-pass and echo are enabled
    cv2.putText(
        frame, audio_status, (10, 65),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
    )
    # display hand-placement instructions and keyboard shortcuts
    cv2.putText(
        frame, 'place your WHOLE hand inside the box | S to save current frame, Q/Esc to quit',
        (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
        0.8, (255, 255, 255), 2,
    )

# assembles + displays everything
def show_interface(frame, crop_rgb, landmarks, bounds, gesture, audio_status):
    display_frame = frame.copy()                        # frame: OpenCV BGR camera image
    preview = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR) # crop_rgb: clean uint8 RGB image used 
                                                        # for CNN input, before /255 scaling
    draw_landmarks(display_frame, preview, landmarks, bounds) # landmarks: 21 normalized (x, y) 
                                                              # pairs relative to that crop
    draw_status(display_frame, gesture, audio_status, bounds)
    # display both windows
    cv2.imshow(FRAME_WINDOW, display_frame)
    cv2.imshow(CROP_WINDOW, preview)
    # position them
    cv2.moveWindow(FRAME_WINDOW, 20, 80)
    cv2.moveWindow(CROP_WINDOW, 750, 80) # moved smaller window to the right

# checks to see if user closed a window
def windows_closed():
    return any(
        cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
        for name in (FRAME_WINDOW, CROP_WINDOW)
    )
