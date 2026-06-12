import numpy as np
import cv2 as cv
from matplotlib import pyplot as plt

img1=cv.imread('photo_2_query.jpg', cv.IMREAD_GRAYSCALE)
img2=cv.imread('photo_2_train.jpg', cv.IMREAD_GRAYSCALE)
MIN_MATCH_COUNT=10
FLANN_INDEX_KDTREE=1
threshold=0.7
drzewa=5
sprawdzenia=50
ransac_tol_bledu=5.0
k_n_sasiadow=2

#SIFT
sift=cv.SIFT_create()
kp1, des1=sift.detectAndCompute(img1, None)
kp2, des2=sift.detectAndCompute(img2, None)

#FLANN – dopasowanie
index_params=dict(algorithm=FLANN_INDEX_KDTREE, trees=drzewa)
search_params=dict(checks=sprawdzenia)
flann=cv.FlannBasedMatcher(index_params, search_params)
matches=flann.knnMatch(des1, des2, k=k_n_sasiadow)
#Wszystkie dobre punkty
good=[]
for m, n in matches:
    if m.distance<threshold*n.distance:
        good.append(m)

#Homografia
if len(good)>MIN_MATCH_COUNT:
    #Współrzędne
    src_pts=np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
    dst_pts=np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)
    #Macierz
    M, mask=cv.findHomography(src_pts, dst_pts, cv.RANSAC, ransac_tol_bledu)
    matchesMask=mask.ravel().tolist()
    #Granice wykryty obiekt
    h, w=img1.shape
    pts=np.float32([[0,0], [0,h-1], [w-1, h-1], [w-1,0]]).reshape(-1,1,2)
    dst=cv.perspectiveTransform(pts, M)
    img2_color=cv.cvtColor(img2, cv.COLOR_GRAY2BGR)
    cv.polylines(img2_color, [np.int32(dst)],True,(255,180,0),3,cv.LINE_AA)
    #Wynik
    img2_draw=cv.cvtColor(img2_color,cv.COLOR_BGR2GRAY)
else:
    print(f"Za mało dopasowań:{len(good)}<{MIN_MATCH_COUNT}")
    matchesMask=None

#Rysowanie wyniku dopasowań
draw_params=dict(matchColor=(255, 180, 0),singlePointColor=None,matchesMask=matchesMask,flags=2)
img_result=cv.drawMatches(img1, kp1, img2_draw, kp2, good, None, **draw_params)

#Wyniki
plt.figure(figsize=(32, 14))
plt.imshow(img_result, cmap='gray')
plt.tight_layout()
plt.show()