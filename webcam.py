"""
Webcam code! Calls on functions and classes defined on interface and audio_control, 
since this helps with the cleanliness + readability of my code. Overall, this
runa the webcam-based gesture recognition and controls a local audio file
"""

# import required libraries
import argparse          # read terminal settings (eg. --audio or --camera)
from pathlib import Path # builds + handles file paths
import time

import cv2
import joblib            # to load the saved svm pipeline
import numpy as np
from PIL import Image    # resize image crops using Pillow
import torch             # to load + run the cnn 

from audio_control import AudioController
from interface import crop_bounds, show_interface, windows_closed
from landmark_detection.cnn_model import LandmarkCNN
from gesture_classification.landmark_features import normalize_landmarks

# define root path
PROJECT_ROOT = Path(__file__).resolve().parent

def main():
    # read terminal options, and collects the following:
    parser = argparse.ArgumentParser()
    # (1) camera index, defaults to 1
    parser.add_argument('--camera', type=int, default=1)
    # (2) which of the cnn models to load
    parser.add_argument(
        '--cnn',
        default='models/agent_run_01/trial_01/model/cnn_best.pt',
    )
    # (3) which of the classification models to load
    parser.add_argument('--svm', default='models/svm_6k.joblib')
    # (4) REQUIRED to add the song path
    parser.add_argument('--audio', default='data/audio/song.wav')
    # (5) determine whether the song loops after it's done
    parser.add_argument('--loop', action='store_true')
    # (6) where to save the webcam screenshots
    parser.add_argument(
        '--screenshots',
        default='results/webcam_screenshots',
    )
    # (7) path to save samples
    parser.add_argument(
        '--samples',
        default='results/webcam_samples',
    )
    args = parser.parse_args() # saves these choices
    
    # specify device for cnn inference
    device = torch.device('mps')

    # load the trained CNN + classifier!
    checkpoint = torch.load(
        PROJECT_ROOT / args.cnn,
        map_location='cpu',
        weights_only=True,
    )
    cnn = LandmarkCNN() # read saved cnn checkpoint into cpu memory
    cnn.load_state_dict(checkpoint['model_state_dict'])
    cnn.to(device)      # create cnn architecture + load the trained weights
    cnn.eval()
    classifier = joblib.load(PROJECT_ROOT / args.svm)

    # prepare audio + open the camera
    samples_dir = PROJECT_ROOT / args.samples
    audio_controller = AudioController( # loads song, prepares audio processing
        PROJECT_ROOT / args.audio,
        loop=args.loop,
    )

    print(f'gesture classes are {classifier.classes_}')
    print('hold gestures steady for about half a second!')
    print('S to save sample, Q or Esc to quit')

    camera = cv2.VideoCapture(args.camera) # opens selected camera

    try:
        # check for camera errors
        if not camera.isOpened():
            raise RuntimeError(
                'can\'t open camera! Check permissions or try --camera 0 :('
            )
        # start playback in separate thread
        audio_controller.start()
        # read + crop each frame
        while True:
            ok, frame = camera.read()
            # did reading succeed ??
            if not ok:
                raise RuntimeError('Could not read a webcam frame.')
            # mirror image, calculate placement box + extract region
            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            left, top, right, bottom = crop_bounds(width, height)
            # prepare a clean image before drawing overlays!
            hand_crop = frame[top:bottom, left:right].copy()
            rgb = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2RGB)
            # resize crop image using Pillow
            image = Image.fromarray(rgb).resize(
                (128, 128),
                Image.Resampling.LANCZOS,
            )
            # convert pixel values into 0-1 for appropriate PyTorch format
            pixels = np.asarray(image, dtype=np.float32) / 255.0
            inputs = torch.from_numpy(
                pixels.transpose(2, 0, 1).copy()
            ).unsqueeze(0).to(device)
                # essentially we want to go from...
                # (128,128,3) ––> (3,128,128) ––> (1,3,128,128)
                #  OG image      Move channels      Add batch
                #                    first          dimension
            # predict crop-relative landmarks with CNN >__<
            with torch.inference_mode(): # we don't need to track gradients after training!
                landmarks = (
                    cnn(inputs)
                    .reshape(21, 2)
                    .cpu()
                    .numpy()
                )
            # classify them!
            features = normalize_landmarks(landmarks) # we normalize the features
            gesture = 'Invalid landmarks'
            if features is not None:
                gesture = str(
                    classifier.predict(features.reshape(1, 42))[0]
                )
            # update audio
            action = audio_controller.update_gesture(gesture)
            if action is not None:
                print(
                    f'Audio action: {action} | '
                    f'{audio_controller.status}',
                    flush=True,
                )
            # display interface (clear crop is preserved in case the user saves it)
            show_interface(
                frame, np.asarray(image), landmarks,
                (left, top, right, bottom), gesture,
                audio_controller.status,
            )
            # code to handle key interrupts and saving of frames
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q'), 27):
                break
            if key in (ord('s'), ord('S')):
                samples_dir.mkdir(parents=True, exist_ok=True)
                sample_id = str(time.time_ns())

                image.save(samples_dir / f'{sample_id}.png')
                np.save(
                    samples_dir / f'{sample_id}_landmarks.npy',
                    landmarks,
                )
                print(f'Saved sample: {sample_id}', flush=True)
            if windows_closed():
                break
    
    # clean up
    finally:
        try:
            audio_controller.close()
        finally:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()