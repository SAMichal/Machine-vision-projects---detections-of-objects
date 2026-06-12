import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt

img = cv.imread('photo_1.jpg')
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

#Harris
narozniki=cv.goodFeaturesToTrack(gray, maxCorners=4, qualityLevel=0.01, minDistance=30, useHarrisDetector=True, k=0.04)
narozniki=np.int16(narozniki)
img_harris=img.copy()
for i in narozniki:
    x,y=i.ravel()
    cv.circle(img_harris,(x, y),10,(0,0,255),-1)

#SIFT
sift=cv.SIFT_create()
kp, des=sift.detectAndCompute(gray, None)
img_sift=img.copy()
img_sift=cv.drawKeypoints(gray, kp, img_sift,flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

#Wyniki
fig, axes=plt.subplots(1, 3, figsize=(18, 6))
axes[0].imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))
axes[0].set_title('Obraz do odniesienia')
axes[1].imshow(cv.cvtColor(img_harris, cv.COLOR_BGR2RGB))
axes[1].set_title('Harris')
axes[2].imshow(cv.cvtColor(img_sift, cv.COLOR_BGR2RGB))
axes[2].set_title('SIFT')
print('SIFT ',len(kp),'pkt')
plt.tight_layout()
plt.show()