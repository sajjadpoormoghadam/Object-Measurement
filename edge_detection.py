import cv2 
import matplotlib.pyplot as plt 
import numpy as np 

cap = cv2.VideoCapture(0)

kernel = np.ones((3,3), np.uint8)

while True : 
    _ , frame = cap.read()
    gray = cv2.cvtColor(frame , cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray , (5,5 ) , 0)

    _ , threshold = cv2.threshold(blur , 127 , 255 ,cv2.THRESH_BINARY)
    edges= cv2.Canny(blur , 100 , 255)
    # edges = cv2.morphologyEx(edges , cv2.MORPH_ELLIPSE, kernel)
    contours ,_ = cv2.findContours(threshold , cv2.RETR_EXTERNAL , cv2.CHAIN_APPROX_SIMPLE)


    for i , contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area > 500 : 
            x , y , w , h = cv2.boundingRect(contour)
            frame = cv2.rectangle(frame  , (x, y), (x+w , y+h) , (0,255,0) , 2 )
            cv2.circle(frame, center=(int(x+w/2), int(y+h/2)), radius=2, color=(0, 255, 0), thickness=2)
            cv2.putText(frame , str(w), (int(x+w/2) , y),cv2.FONT_HERSHEY_SIMPLEX, 1.0,(0, 0, 255))
            cv2.putText(frame , str(h), (x+w, int(y+h/2)),cv2.FONT_HERSHEY_SIMPLEX, 1.0,(0, 0, 255))
            

    cv2.imshow("frame" , frame)
    cv2.imshow("edges" ,threshold )
    if cv2.waitKey(30) & 0xFF == 27:
        break

cv2.destroyAllWindows()