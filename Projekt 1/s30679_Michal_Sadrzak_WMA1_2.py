import numpy as np
import cv2
import sys

cap = cv2.VideoCapture('rgb_ball_720.mp4')
if not cap.isOpened():
    sys.exit("Nie można otworzyć pliku")

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_bound1 = np.array([0, 200, 80])
    upper_bound1 = np.array([10, 255, 255])
    lower_bound2 = np.array([170, 200, 80])
    upper_bound2 = np.array([180, 255, 255])
    mask1 = cv2.inRange(hsv, lower_bound1, upper_bound1)
    mask2 = cv2.inRange(hsv, lower_bound2, upper_bound2)
    mask = mask1 + mask2
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    #Kolorowanie
    pilka=cv2.bitwise_and(frame, frame, mask=mask)

    #Kontur
    contours, _=cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest)
        if M["m00"]>0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            cv2.circle(pilka,(cX, cY), 5, (255, 255, 255), -1)
            cv2.putText(pilka, "czerwona pilka", (cX-50, cY-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    cv2.imshow("Czerwona pilka", pilka)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()