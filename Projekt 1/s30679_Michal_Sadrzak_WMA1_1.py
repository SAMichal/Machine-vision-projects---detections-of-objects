import cv2
import sys
import numpy as np

#Wyświetlanie
def imshow(title, image):
    cv2.imshow(title,image)
    k = cv2.waitKey(0)
    cv2.destroyAllWindows()
    return

#Import pliku
img = cv2.imread('red_ball.jpg')
if img is None:
    sys.exit("Nie znaleziono obrazu!")

#Z RGB do HSV
format_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

#Kolory i maska z kolorów
lower_bound = np.array([0, 70, 50])
upper_bound = np.array([10, 255, 255])
lower_bound2 = np.array([170, 70, 50])
upper_bound2 = np.array([180, 255, 255])
mask1 = cv2.inRange(format_hsv, lower_bound, upper_bound)
mask2 = cv2.inRange(format_hsv, lower_bound2, upper_bound2)
mask = mask1 + mask2

#Operacje morfologiczne
kernel = np.ones((7,7),np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

#kontur
contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
output = cv2.drawContours(img, contours, -1, (0, 0, 255), 3)

#Srodek ciezkosci
M=cv2.moments(mask)
cX = int(M["m10"] / M["m00"])
cY = int(M["m01"] / M["m00"])
cv2.circle(img, (cX, cY), 5, (255, 255, 255), -1)
cv2.putText(img, "czerwona pilka", (cX - 50, cY - 20),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
imshow("Zaznaczona pilka ze srodkiem ciezkosci", img)