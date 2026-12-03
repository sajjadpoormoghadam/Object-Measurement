
import cv2
import numpy as np
from collections import deque

cap = cv2.VideoCapture(0)

KNOWN_COIN_DIAMETER = 29.3  # mm (مقدار موقت؛ با کولیس بررسی شود)

radius_history = deque(maxlen=15)

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera not found!")
        break

    # Preprocessing
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(
        gray,
        (9, 9),
        2
    )

    # Circle detection
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=40,
        param1=100,
        param2=35,
        minRadius=15,
        maxRadius=150
    )

    if circles is not None:

        circles = np.round(circles[0]).astype(int)

        # انتخاب بزرگ‌ترین دایره به عنوان سکه
        coin = max(circles, key=lambda c: c[2])

        coin_x, coin_y, coin_r = coin

        # ذخیره شعاع تشخیص داده شده
        radius_history.append(coin_r)

        # میانگین‌گیری مقاوم در برابر داده پرت
        average_radius = np.median(radius_history)

        # محاسبه ضریب تبدیل
        pixel_to_mm = KNOWN_COIN_DIAMETER / (2 * average_radius)

        # رسم سکه
        cv2.circle(
            frame,
            (coin_x, coin_y),
            coin_r,
            (0, 255, 0),
            2
        )

        cv2.circle(
            frame,
            (coin_x, coin_y),
            3,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            frame,
            f"Coin Radius: {average_radius:.2f} px",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # -----------------------------
        # Measuring other circles
        # -----------------------------

        for x, y, r in circles:

            # رد کردن دایره انتخاب شده به عنوان سکه
            if np.array_equal([x, y, r], coin):
                continue

            # محاسبه قطر واقعی
            diameter_px = 2 * r
            diameter_mm = diameter_px * pixel_to_mm

            # رسم دایره
            cv2.circle(
                frame,
                (x, y),
                r,
                (255, 0, 0),
                2
            )

            # نمایش اندازه
            cv2.putText(
                frame,
                f"{diameter_mm:.1f} mm",
                (x - 40, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

    else:
        cv2.putText(
            frame,
            "No circles detected",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

    cv2.imshow("Circle Measurement", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
