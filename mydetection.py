import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
# We set max_num_hands to 2 so you can eventually do the Heart and Namaste
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# IDs for the tips of the 5 fingers: Thumb, Index, Middle, Ring, Pinky
tipIds = [4, 8, 12, 16, 20]

while True:
    success, img = cap.read()
    if not success: break

    # Flip the image horizontally for a selfie-view display
    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            lm_list = []
            for id, lm in enumerate(hand_landmarks.landmark):
                # Convert the decimal coordinates to actual pixel coordinates
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append([id, cx, cy])

            if len(lm_list) != 0:
                fingers = []

                # 1. THUMB: Check if it's pointing to the side (X coordinate)
                if lm_list[tipIds[0]][1] > lm_list[tipIds[0] - 1][1]:
                    fingers.append(1) # Open
                else:
                    fingers.append(0) # Closed

                # 2. OTHER 4 FINGERS: Check if tip is higher than knuckle (Y coordinate)
                for id in range(1, 5):
                    if lm_list[tipIds[id]][2] < lm_list[tipIds[id] - 2][2]:
                        fingers.append(1) # Open
                    else:
                        fingers.append(0) # Closed

                # --- GESTURE LOGIC ---
                total_fingers = fingers.count(1)
                gesture_name = ""

                # Rule for Thumbs Up (Thumb open, all others closed)
                if fingers == [1, 0, 0, 0, 0]:
                    # Check if thumb tip is physically higher than its base
                    if lm_list[4][2] < lm_list[2][2]: 
                        gesture_name = "Thumbs Up! 👍"
                
                # Rule for Peace Sign (Index and Middle open, others closed)
                elif fingers == [0, 1, 1, 0, 0]:
                    gesture_name = "Peace ✌️"
                
                # Default to just counting fingers
                else:
                    gesture_name = f"Number: {total_fingers}"

                # Draw the text on the screen
                cv2.putText(img, gesture_name, (45, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                            2, (0, 255, 0), 3)

    cv2.imshow("Smart Gesture Tracker", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()