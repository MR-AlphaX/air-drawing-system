import cv2
import mediapipe as mp
import numpy as np
import math

from mediapipe.python.solutions import hands as mp_hands
from mediapipe.python.solutions import drawing_utils as mp_drawing


def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def is_open_palm(hand):
    lm = hand.landmark
    wrist = lm[mp_hands.HandLandmark.WRIST]

    
    fingers_open = all(
        distance(lm[tip], wrist) > distance(lm[pip], wrist) * 1.12
        for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]
    )

    
    thumb_open = distance(lm[4], wrist) > distance(lm[3], wrist) * 1.12

    return fingers_open and thumb_open


def erase_palm_area(canvas, hand, width, height):
    lm = hand.landmark

    
    palm_ids = [0, 5, 9, 13, 17]
    center_x = int(sum(lm[i].x * width for i in palm_ids) / len(palm_ids))
    center_y = int(sum(lm[i].y * height for i in palm_ids) / len(palm_ids))

    
    x5, y5 = int(lm[5].x * width), int(lm[5].y * height)
    x17, y17 = int(lm[17].x * width), int(lm[17].y * height)
    palm_width = math.hypot(x5 - x17, y5 - y17)
    radius = max(20, int(palm_width * 0.65))

    
    cv2.circle(canvas, (center_x, center_y), radius, (0, 0, 0), -1)

### var####
camera = cv2.VideoCapture(0)
canvas = None
previous_point = None
current_color=(0,255,255)
color= "yellow"

with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
) as hands:

    while True:
        ok, frame = camera.read()
        if not ok:
            break
        # to flip the pic
        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]

        if canvas is None:
            canvas = np.zeros_like(frame)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]

            
            mp_drawing.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS,
            )

            open_palm = is_open_palm(hand)

            if open_palm:
                
                erase_palm_area(canvas, hand, width, height)
                previous_point = None

            else:
                lm = hand.landmark
                index_tip = lm[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                index_pip = lm[mp_hands.HandLandmark.INDEX_FINGER_PIP]
                middle_tip = lm[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
                middle_pip = lm[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
                ring_tip= lm[mp_hands.HandLandmark.RING_FINGER_TIP]
                ring_pip= lm[mp_hands.HandLandmark.RING_FINGER_PIP]
                pinky_tip= lm[mp_hands.HandLandmark.PINKY_TIP]
                pinky_pip= lm[mp_hands.HandLandmark.PINKY_PIP]



                x = int(index_tip.x * width)
                y = int(index_tip.y * height)

             
                index_up = index_tip.y < index_pip.y
                index_down= index_tip.y > index_pip.y
                middle_down = middle_tip.y > middle_pip.y
                middle_up= middle_tip.y < middle_pip.y
                ring_up= ring_tip.y < ring_pip.y
                ring_down= ring_tip.y > ring_pip.y
                pinky_up= pinky_tip.y < pinky_pip.y
                pinky_down= pinky_tip.y >  pinky_pip.y

                drawing = index_up and middle_down

                cv2.circle(frame, (x, y), 9, (0, 255, 0), -1)
                
                # red color
                if index_up and middle_up  and ring_down and pinky_down:
                    color='red'
                    current_color=(0,0,255)
                    previous_point= None
                # blue color    
                if middle_up and ring_up and pinky_up and index_down:
                    color="blue"
                    current_color=(255,255,0)
                    previous_point=None
                # yellow color  
                if index_up and middle_up and ring_up and pinky_down:
                    color='yellow'
                    current_color=(0,255,255)
                    previous_point=None


                if drawing and previous_point is not None:
                    cv2.line(canvas, previous_point, (x, y), current_color, 5)

                previous_point = (x, y) if drawing else None

        else:
            previous_point = None

        output = cv2.addWeighted(frame, 1, canvas, 1, 0)

        cv2.putText(
            output,
            f"current_color: {color}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            current_color,
            1,
        )

        cv2.imshow("Air Drawing", output)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()