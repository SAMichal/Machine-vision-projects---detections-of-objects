import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

def szukaj_monet(wybrane_zdj):
    zdj = cv.imread(wybrane_zdj)
    hsv = cv.cvtColor(zdj, cv.COLOR_BGR2HSV)

    #Maski do tacy
    maska_taca = cv.inRange(hsv, np.array([5, 175, 100]), np.array([20, 255, 255]))
    kernel = np.ones((10, 10), np.uint8)
    maska_taca = cv.morphologyEx(maska_taca, cv.MORPH_CLOSE, kernel)

    # plt.figure(figsize=(10, 8))
    # plt.imshow(maska_taca, cmap='gray')
    # plt.title(f"Maska tacy dla: {wybrane_zdj}")
    # plt.axis("off")
    # plt.show()

    kontur_tacy_wspolrzedne, _ = cv.findContours(maska_taca, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    #Taca i pole tacy
    kontur_tacy = None
    pole_tacy = 0
    if kontur_tacy_wspolrzedne:
        kontur_tacy = max(kontur_tacy_wspolrzedne, key=cv.contourArea)
        pole_tacy = cv.contourArea(kontur_tacy)

    #Wykrywanie monet
    odcienie_szarosci = cv.cvtColor(zdj, cv.COLOR_BGR2GRAY)
    usun_szum = cv.medianBlur(odcienie_szarosci, 5)
    monety = cv.HoughCircles(usun_szum, cv.HOUGH_GRADIENT, dp=1, minDist=45, param1=50, param2=41, minRadius=15, maxRadius=50)

    wynik_liczba_monet = {"5zl_tacka": 0, "5gr_tacka": 0, "5zl_poza": 0, "5gr_poza": 0}
    zdj_wynikowe = zdj.copy()

    #Rysowanie tacy, kontury
    if kontur_tacy is not None:
        cv.drawContours(zdj_wynikowe, [kontur_tacy], -1, (0, 0, 255), 3)

    #Rysowanie monet
    if monety is not None:
        monety=np.uint16(np.around(monety))
        for i in monety[0, :]:
            srodek_x, srodek_y, promien=i[0],i[1],i[2]
            #Sprawdzam czy srodek monety jest wewnatrz tacki
            cz_na_tacy_liczba=cv.pointPolygonTest(kontur_tacy,(float(srodek_x),float(srodek_y)),False)
            czy_na_tacy=False
            if cz_na_tacy_liczba>=0:
                czy_na_tacy=True

            if promien>=33:
                czy_5zl=True
            else:
                czy_5zl=False

            if czy_5zl:
                if czy_na_tacy:
                    color=(203, 192, 255)
                    key="5zl_tacka"
                else:
                    color=(0, 255, 255)
                    key="5zl_poza"
            else:
                if czy_na_tacy:
                    color=(255, 255, 0)
                    key ="5gr_tacka"
                else:
                    color=(255, 0, 0)
                    key="5gr_poza"
            wynik_liczba_monet[key] +=1

            #Zaznaczanie monet
            cv.circle(zdj_wynikowe, (srodek_x,srodek_y),promien, color,3)
    #Wyniki konsola
    print(f"Zdjęcie: {wybrane_zdj}")
    if kontur_tacy is not None:
        print(f"Pole powierzchni tacy: {pole_tacy} pixeli kwadratowych")
    else:
        print("Brak tacy")
    print(f"Monety na tacy:     5zł: {wynik_liczba_monet['5zl_tacka']}, 5gr: {wynik_liczba_monet['5gr_tacka']}")
    print(f"Monety poza tacką:   5zł: {wynik_liczba_monet['5zl_poza']}, 5gr: {wynik_liczba_monet['5gr_poza']}")
    print("\n")
    return wynik_liczba_monet, zdj_wynikowe

#Wyniki
zdjecia = ["tray8.jpg", "tray7.jpg", "tray3.jpg"]
for zdjecie in zdjecia:
    liczby, zdjecie_odp=szukaj_monet(zdjecie)
    if zdjecie_odp is not None:
        plt.figure(figsize=(25, 12))
        plt.imshow(cv.cvtColor(zdjecie_odp, cv.COLOR_BGR2RGB))
        plt.title(f"Detekcja: {zdjecie}")
        plt.axis("off")
        plt.show()